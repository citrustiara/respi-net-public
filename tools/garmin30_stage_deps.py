"""Sleep-stage dependencies in 30 Garmin nights: time since sleep onset, heart rate, breathing rate.

Simple multinomial logistic models are compared on whole held-out nights (leave-one-night-out over the
development nights).  Labels are Garmin's own sleep stages, so every score here is agreement with
Garmin, not with polysomnography.

Nights shared with the radar (2001-07-17 excluded radar night, 2001-02-14 and 2001-07-15) are held out
from fitting the stage classifier. The radar comparison includes classical and cross-validated
network heart-rate estimates on 11 and a recorded session.

    .venv/bin/python tools/garmin30_stage_deps.py
"""

from __future__ import annotations

import argparse
import json
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.optimize import minimize

from respi_net.garmin_fit import extract_garmin_reference

ROOT = Path(__file__).resolve().parents[1]
GARMIN30 = Path("/path/to/local-user/Documents/Codex/2001-08-12/znaj/outputs/garmin-wellness-30-dni-2001-10-28")
RADAR_EPOCHS = ROOT / "data" / "processed" / "sleep_epochs" / "epochs.csv"
HR_PREDICTIONS = ROOT / "runs" / "sleep_heart_rate" / "predictions_with_nov12.npz"
HR_FOLDS = HR_PREDICTIONS.with_name("summary_with_nov12.json")
OUT = ROOT / "runs" / "garmin30_stages"

STAGES = ("awake", "light", "deep", "rem")
CODE_TO_CLASS = {1: 0, 2: 1, 3: 2, 4: 3}  # Garmin sleep_level codes; 0 = unmeasurable, dropped
RADAR_NIGHTS = ("2001-07-17", "2001-02-14", "2001-07-15")
PAIRED_NIGHTS = RADAR_NIGHTS[1:]
MAX_GAP_MIN = 5
SMOOTH_MIN = 5  # centred rolling mean of class probabilities, same for every model
L2 = 1e-2
FEATURE_SETS = {
    "time": ("time",),
    "hr": ("hr",),
    "rr": ("rr",),
    "time+hr": ("time", "hr"),
    "time+rr": ("time", "rr"),
    "hr+rr": ("hr", "rr"),
    "time+hr+rr": ("time", "hr", "rr"),
}
TIME_KNOTS = np.array([0.0, 1.5, 3.0, 4.5, 6.0, 8.0, 11.0])


# ----------------------------------------------------------------------------------------------- data

def load_garmin_nights(root: Path = GARMIN30) -> pd.DataFrame:
    manifest = json.loads((root / "manifest.json").read_text())
    frames = []
    for export in manifest["exports"]:
        date = export["date"]
        interval = export["sleep_intervals"][0]
        start, end = pd.Timestamp(interval["start_local"]), pd.Timestamp(interval["end_local"])
        g = extract_garmin_reference(root / "fit" / date)
        frames.append(night_frame(date, g, start, end))
    return pd.concat(frames, ignore_index=True)


def stage_at(times: pd.DatetimeIndex, levels: pd.DataFrame, start, end) -> np.ndarray:
    lv = levels.assign(local_time=pd.to_datetime(levels["local_time"])).sort_values("local_time")
    lv = lv[(lv["local_time"] >= start - pd.Timedelta("15min")) & (lv["local_time"] < end)]
    idx = np.searchsorted(lv["local_time"].to_numpy(), times.to_numpy(), side="right") - 1
    codes = lv["sleep_level_code"].to_numpy()
    out = np.full(len(times), -1)
    ok = idx >= 0
    out[ok] = [CODE_TO_CLASS.get(int(c), -1) for c in codes[idx[ok]]]
    out[(times < start) | (times >= end)] = -1
    return out


def on_grid(frame: pd.DataFrame, column: str, grid: pd.DatetimeIndex) -> np.ndarray:
    samples = pd.Series(frame[column].to_numpy(dtype=float), index=pd.to_datetime(frame["local_time"]))
    samples = samples.dropna().groupby(level=0).mean()
    if samples.empty:
        return np.full(len(grid), np.nan)
    expanded = samples.reindex(samples.index.union(grid))
    anchors = expanded.index.to_series().where(expanded.notna())
    bracket = anchors.bfill() - anchors.ffill()
    values = expanded.interpolate(method="time", limit_area="inside")
    return values.where(bracket <= pd.Timedelta(minutes=MAX_GAP_MIN)).reindex(grid).to_numpy(dtype=float)


def night_frame(date: str, g, start, end) -> pd.DataFrame:
    lv = g.sleep_levels.assign(local_time=pd.to_datetime(g.sleep_levels["local_time"]))
    first = lv[(lv["local_time"] >= start - pd.Timedelta("15min")) & (lv["local_time"] < end)]["local_time"].min()
    onset = max(start, first)
    grid = pd.date_range(onset.ceil("min"), end, freq="1min", inclusive="left")
    df = pd.DataFrame({"night": date, "time": grid})
    df["t_h"] = (grid - start).total_seconds() / 3600.0
    df["stage"] = stage_at(grid, g.sleep_levels, start, end)
    df["hr"] = on_grid(g.heart_rate, "garmin_hr_bpm", grid)
    df["rr"] = on_grid(g.respiration_rate, "garmin_rr_bpm", grid)
    return df


# ------------------------------------------------------------------------------------------- features

def robust_z(x: np.ndarray) -> tuple[np.ndarray, float]:
    if not np.isfinite(x).any():
        return np.full(len(x), np.nan), 1.0
    med = np.nanmedian(x)
    q75, q25 = np.nanpercentile(x, [75, 25])
    scale = max((q75 - q25) / 1.349, 1e-3)
    return (x - med) / scale, scale


def signal_features(raw: np.ndarray, name: str) -> dict[str, np.ndarray]:
    z, scale = robust_z(raw)
    zs = pd.Series(z)
    xs = pd.Series(raw)
    med5 = zs.rolling(5, center=True, min_periods=1).median()
    return {
        f"{name}_z": z,
        f"{name}_med5": med5.to_numpy(),
        f"{name}_med5_sq": (med5.clip(-4, 4) ** 2).to_numpy(),
        f"{name}_sd5": (xs.rolling(5, center=True, min_periods=3).std() / scale).to_numpy(),
        f"{name}_sd15": (xs.rolling(15, center=True, min_periods=8).std() / scale).to_numpy(),
        f"{name}_dev30": (zs - zs.rolling(31, center=True, min_periods=5).median()).to_numpy(),
    }


def time_basis(hours: np.ndarray) -> np.ndarray:
    k = 3
    t = np.concatenate([[TIME_KNOTS[0]] * k, TIME_KNOTS, [TIME_KNOTS[-1]] * k])
    h = np.clip(hours, TIME_KNOTS[0], TIME_KNOTS[-1] - 1e-6)
    return BSpline.design_matrix(h, t, k).toarray()[:, 1:]  # drop one column (intercept is separate)


def night_features(night: pd.DataFrame, groups: tuple[str, ...], *, hr=None, rr=None, onset_shift_min: float = 0.0) -> np.ndarray:
    cols = []
    if "time" in groups:
        cols.append(time_basis(np.clip(night["t_h"].to_numpy() + onset_shift_min / 60.0, 0, None)))
    for name, raw in (("hr", hr), ("rr", rr)):
        if name in groups:
            raw = night[name].to_numpy() if raw is None else raw
            cols.append(np.column_stack(list(signal_features(raw, name).values())))
    return np.column_stack(cols)


# ---------------------------------------------------------------------------------------------- model

@dataclass
class Logistic:
    mean: np.ndarray
    std: np.ndarray
    w: np.ndarray  # (features+1, classes)

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, classes: int = len(STAGES), l2: float = L2) -> "Logistic":
        # Impute missing features with the training mean after scaling.
        mean = np.nanmean(x, axis=0)
        std = np.nanstd(x, axis=0) + 1e-6
        xs = np.column_stack([np.nan_to_num((x - mean) / std), np.ones(len(x))])
        counts = np.bincount(y, minlength=classes).astype(float)
        cw = np.where(counts > 0, len(y) / (classes * np.maximum(counts, 1)), 0.0)
        sw = cw[y] / cw[y].sum()
        onehot = np.eye(classes)[y]
        d = xs.shape[1]

        def loss(flat):
            w = flat.reshape(d, classes)
            logits = xs @ w
            logits -= logits.max(1, keepdims=True)
            logp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
            p = np.exp(logp)
            reg = 0.5 * l2 * np.sum(w[:-1] ** 2)
            grad = xs.T @ ((p - onehot) * sw[:, None])
            grad[:-1] += l2 * w[:-1]
            return -np.sum(sw * np.sum(onehot * logp, 1)) + reg, grad.ravel()

        res = minimize(loss, np.zeros(d * classes), jac=True, method="L-BFGS-B", options={"maxiter": 2000})
        if not res.success:
            raise RuntimeError(f"Logistic fit failed: {res.message}")
        return cls(mean, std, res.x.reshape(d, classes))

    def proba(self, x: np.ndarray) -> np.ndarray:
        xs = np.column_stack([np.nan_to_num((x - self.mean) / self.std), np.ones(len(x))])
        logits = xs @ self.w
        logits -= logits.max(1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(1, keepdims=True)


def smooth(p: np.ndarray, width: int = SMOOTH_MIN) -> np.ndarray:
    return pd.DataFrame(p).rolling(width, center=True, min_periods=1).mean().to_numpy()


# -------------------------------------------------------------------------------------------- metrics

def confusion(y, p, k=len(STAGES)):
    c = np.zeros((k, k))
    np.add.at(c, (y, p), 1)
    return c


def kappa(y, p) -> float:
    c = confusion(y, p)
    n = c.sum()
    po = np.trace(c) / n
    pe = float((c.sum(0) * c.sum(1)).sum()) / n**2
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def f1s(y, p) -> np.ndarray:
    c = confusion(y, p)
    tp = np.diag(c)
    prec = tp / np.maximum(c.sum(0), 1)
    rec = tp / np.maximum(c.sum(1), 1)
    return np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)


def macro_f1(y, p) -> float:
    present = np.bincount(y, minlength=len(STAGES)) > 0
    return float(f1s(y, p)[present].mean())


def bootstrap_nights(per_night: dict[str, tuple[np.ndarray, np.ndarray]], metric, n: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    names = list(per_night)
    vals = []
    for _ in range(n):
        pick = rng.choice(names, len(names), replace=True)
        y = np.concatenate([per_night[k][0] for k in pick])
        p = np.concatenate([per_night[k][1] for k in pick])
        vals.append(metric(y, p))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


# ------------------------------------------------------------------------------------- perturbations

def ar1(n: int, sigma: float, tau_min: float, rng) -> np.ndarray:
    if sigma <= 0:
        return np.zeros(n)
    a = np.exp(-1.0 / tau_min)
    e = rng.normal(0, sigma * np.sqrt(1 - a * a), n)
    out = np.empty(n)
    out[0] = rng.normal(0, sigma)
    for i in range(1, n):
        out[i] = a * out[i - 1] + e[i]
    return out


def block_mask(n: int, frac: float, rng, lo: int = 2, hi: int = 15) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    if frac <= 0:
        return mask
    while mask.mean() < frac:
        length = int(rng.integers(lo, hi + 1))
        start = int(rng.integers(0, max(n - length + 1, 1)))
        mask[start:start + length] = True
    return mask


def attenuate_hr_peaks(hr: np.ndarray, retained: float) -> np.ndarray:
    if not np.isfinite(hr).any():
        return hr.copy()
    threshold = np.nanquantile(hr, 0.75)
    return hr - (1 - retained) * np.maximum(hr - threshold, 0)


def perturb(night: pd.DataFrame, rng, *, hr_noise=0.0, hr_peak_retained=1.0, hr_gaps=0.0, rr_noise=0.0,
            rr_half=0.0, rr_gaps=0.0) -> tuple[np.ndarray, np.ndarray]:
    hr = night["hr"].to_numpy()
    rr = night["rr"].to_numpy()
    n = len(hr)
    hr = attenuate_hr_peaks(hr, hr_peak_retained) + ar1(n, hr_noise, 3.0, rng)
    rr = rr + ar1(n, rr_noise, 2.0, rng)
    rr = np.where(block_mask(n, rr_half, rng, 1, 5), rr / 2.0, rr)
    hr[block_mask(n, hr_gaps, rng)] = np.nan
    rr[block_mask(n, rr_gaps, rng)] = np.nan
    return hr, rr


RADAR_LIKE = dict(hr_noise=3.5, hr_peak_retained=0.6, hr_gaps=0.30, rr_noise=1.7, rr_half=0.08, rr_gaps=0.15)
RADAR_LIKE_SHIFT = 30.0
SWEEPS = {
    "hr_noise": [0, 2, 4, 6],
    "hr_peak_retained": [1.0, 0.8, 0.6, 0.4],
    "hr_gaps": [0, 0.15, 0.3, 0.5],
    "rr_noise": [0, 1, 2, 3],
    "rr_half": [0, 0.05, 0.10, 0.20],
    "rr_gaps": [0, 0.15, 0.3, 0.5],
    "onset_shift_min": [0, 15, 30, 60],
}


# ------------------------------------------------------------------------------------------ pipeline

def crossval(nights: dict[str, pd.DataFrame], groups, *, test_inputs=None, train_inputs=None, models=None):
    """Leave-one-night-out.  test_inputs(name, night) -> (hr, rr, shift) for the held-out night;
    train_inputs(name, night) likewise for training nights.  Returns {night: (y, pred, proba)}."""
    if models is None:
        models = {}
    feats = {}
    if not models or not test_inputs:
        for name, night in nights.items():
            hr, rr, sh = train_inputs(name, night) if train_inputs else (None, None, 0.0)
            feats[name] = night_features(night, groups, hr=hr, rr=rr, onset_shift_min=sh)
    out = {}
    for test in nights:
        if test not in models:
            x = np.vstack([feats[k][nights[k]["stage"].to_numpy() >= 0] for k in nights if k != test])
            y = np.concatenate([nights[k]["stage"].to_numpy()[nights[k]["stage"].to_numpy() >= 0] for k in nights if k != test])
            models[test] = Logistic.fit(x, y)
        model = models[test]
        night = nights[test]
        if test_inputs:
            hr, rr, sh = test_inputs(test, night)
            xt = night_features(night, groups, hr=hr, rr=rr, onset_shift_min=sh)
        else:
            xt = feats[test]
        prob = smooth(model.proba(xt))
        keep = night["stage"].to_numpy() >= 0
        out[test] = (night["stage"].to_numpy()[keep], prob.argmax(1)[keep], prob[keep])
    return out


def summarise(res, boot=True) -> dict:
    y = np.concatenate([v[0] for v in res.values()])
    p = np.concatenate([v[1] for v in res.values()])
    pairs = {k: (v[0], v[1]) for k, v in res.items()}
    per_night = {k: kappa(*pairs[k]) for k in pairs}
    s = {
        "kappa": kappa(y, p),
        "macro_f1": macro_f1(y, p),
        "accuracy": float(np.mean(y == p)),
        "f1": dict(zip(STAGES, map(float, f1s(y, p)))),
        "kappa_night_median": float(np.nanmedian(list(per_night.values()))),
        "kappa_per_night": per_night,
        "confusion": confusion(y, p).astype(int).tolist(),
    }
    if boot:
        s["kappa_ci"] = bootstrap_nights(pairs, kappa)
        s["macro_f1_ci"] = bootstrap_nights(pairs, macro_f1)
    return s


def paired_diff(a, b, n=2000, seed=1):
    """Bootstrap over nights of pooled-kappa difference a - b (same nights)."""
    rng = np.random.default_rng(seed)
    names = list(a)
    vals = []
    for _ in range(n):
        pick = rng.choice(names, len(names), replace=True)
        ya = np.concatenate([a[k][0] for k in pick]); pa = np.concatenate([a[k][1] for k in pick])
        pb = np.concatenate([b[k][1] for k in pick])
        vals.append(kappa(ya, pa) - kappa(ya, pb))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def describe(df: pd.DataFrame) -> dict:
    """Per-stage medians of the night-normalised signals, and stage share by hour since onset."""
    rows = []
    for name, night in df.groupby("night"):
        f = {**signal_features(night["hr"].to_numpy(), "hr"), **signal_features(night["rr"].to_numpy(), "rr")}
        rows.append(pd.DataFrame({"night": name, "stage": night["stage"].to_numpy(), "t_h": night["t_h"].to_numpy(),
                                  "hr_bpm": night["hr"].to_numpy(), "rr_bpm": night["rr"].to_numpy(),
                                  **{k: v for k, v in f.items() if k in ("hr_z", "rr_z", "hr_sd5", "rr_sd5", "rr_sd15")}}))
    d = pd.concat(rows)
    d = d[d["stage"] >= 0]
    by_stage = {}
    for c, stage in enumerate(STAGES):
        s = d[d["stage"] == c]
        by_stage[stage] = {
            "minutes": int(len(s)),
            **{f"{col}_median": float(s[col].median()) for col in ("hr_bpm", "rr_bpm", "hr_z", "rr_z", "hr_sd5", "rr_sd5")},
            **{f"{col}_iqr": [float(s[col].quantile(0.25)), float(s[col].quantile(0.75))] for col in ("hr_z", "rr_z", "rr_sd5")},
        }
    d["hour"] = np.floor(d["t_h"]).clip(upper=9).astype(int)
    share = d.groupby("hour")["stage"].value_counts(normalize=True).unstack(fill_value=0)
    share.columns = [STAGES[c] for c in share.columns]
    return {"by_stage": by_stage, "share_by_hour": share.round(3).to_dict(orient="index"),
            "nights_by_hour": d.groupby("hour")["night"].nunique().to_dict(), "_table": d}


# ------------------------------------------------------------------------------------- radar nights

def radar_onset(r: pd.DataFrame) -> pd.Timestamp:
    """First 10-minute block with at least 80% quiet epochs with presence."""
    still = ((r["movement_fraction"] < 0.2) & (r["no_presence_fraction"] <= 0.2)).astype(float)
    still = pd.Series(still.to_numpy(), index=r["centre_time"]).resample("30s").first().fillna(0)
    frac = still.rolling(20, min_periods=20).mean().shift(-19)
    hit = np.flatnonzero(frac.to_numpy() >= 0.8)
    return still.index[hit[0]] if len(hit) else pd.NaT


def radar_inputs(date: str, night: pd.DataFrame, radar: pd.DataFrame, predicted, folds: dict):
    """Align radar estimates by window centre to the shared evaluation grid."""
    r = radar.loc[radar["night"] == date].sort_values("elapsed_s").set_index("elapsed_s")
    duration_s = r.index.to_numpy() - r["window_start_s"].to_numpy()
    r["centre_time"] = pd.to_datetime(r["clock_time"]) - pd.to_timedelta(duration_s / 2, unit="s")
    for col in ("hr_bpm", "rr_bpm"):
        r[col] = r[col].where(r[col] > 0)

    if date in folds[date]["train"]:
        raise ValueError(f"Heart-rate network was trained on its test night {date}")
    ends = predicted[f"{date}|end_s"]
    if not r.index.is_unique or not pd.Index(ends).isin(r.index).all():
        raise ValueError(f"Heart-rate windows do not align on {date}")
    paired = r.loc[ends].copy()
    if not np.allclose(paired["hr_bpm"], predicted[f"{date}|pipeline"], equal_nan=True):
        raise ValueError(f"Classical heart-rate estimates do not match the archived fold on {date}")
    for variant in ("shared", "shared-pre"):
        paired[variant] = np.mean([predicted[f"{date}|{variant}|{seed}|bpm"] for seed in range(3)], axis=0)
    paired["watch_hr"] = predicted[f"{date}|label"]
    common = paired.dropna(subset=["hr_bpm", "shared", "shared-pre", "watch_hr"])
    matched_mae = {variant: float((common[col] - common["watch_hr"]).abs().mean())
                   for variant, col in (("classical", "hr_bpm"), ("shared", "shared"), ("shared-pre", "shared-pre"))}

    grid = pd.DatetimeIndex(night["time"])

    def grid_values(frame: pd.DataFrame, col: str) -> np.ndarray:
        return on_grid(frame.rename(columns={"centre_time": "local_time"}), col, grid)

    hr = {"classical": grid_values(r, "hr_bpm")}
    hr.update({variant: grid_values(paired, variant) for variant in ("shared", "shared-pre")})
    hr_common = {"classical": grid_values(common, "hr_bpm")}
    hr_common.update({variant: grid_values(common, variant) for variant in ("shared", "shared-pre")})
    rr = grid_values(r, "rr_bpm")
    start = grid[0] - pd.to_timedelta(night["t_h"].iloc[0], unit="h")
    shift = (start - radar_onset(r)).total_seconds() / 60
    if not np.isfinite(shift):
        raise ValueError(f"No radar onset identified on {date}")
    return {"hr": hr, "hr_common": hr_common, "rr": rr, "onset_shift_min": shift,
            "network_windows": len(paired), "common_hr_windows": len(common), "matched_hr_mae": matched_mae}


# --------------------------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--garmin-root", type=Path, default=GARMIN30)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = load_garmin_nights(args.garmin_root)
    df.to_csv(args.out / "minutes.csv", index=False)
    all_nights = {k: v.reset_index(drop=True) for k, v in df.groupby("night")}
    dev = {k: v for k, v in all_nights.items() if k not in RADAR_NIGHTS}
    held = {k: v for k, v in all_nights.items() if k in RADAR_NIGHTS}
    report: dict = {
        "nights_total": len(all_nights), "nights_dev": sorted(dev), "nights_radar_heldout": sorted(held),
        "minutes_labelled_dev": int(sum((v["stage"] >= 0).sum() for v in dev.values())),
        "hr_coverage_dev": float(np.mean([np.isfinite(v["hr"]).mean() for v in dev.values()])),
        "rr_coverage_dev": float(np.mean([np.isfinite(v["rr"]).mean() for v in dev.values()])),
        "settings": {"model": "multinomial logistic, balanced class weights", "l2": L2,
                     "prob_smoothing_min": SMOOTH_MIN, "time_knots_h": TIME_KNOTS.tolist(),
                     "max_interpolation_bracket_min": MAX_GAP_MIN,
                     "missing_features": "training-column mean after standardisation",
                     "simulation_repetitions": args.seeds,
                     "radar_like": RADAR_LIKE, "radar_like_onset_shift_min": RADAR_LIKE_SHIFT},
    }

    desc = describe(pd.concat(dev.values()))
    desc.pop("_table").to_csv(args.out / "dev_minutes_features.csv", index=False)
    report["dependencies"] = desc

    # majority-class reference
    y_all = np.concatenate([v["stage"].to_numpy()[v["stage"].to_numpy() >= 0] for v in dev.values()])
    report["majority_class"] = STAGES[int(np.bincount(y_all).argmax())]
    report["stage_share_dev"] = dict(zip(STAGES, (np.bincount(y_all, minlength=4) / len(y_all)).round(3).tolist()))

    # 1. feature-set comparison on the development nights
    results = {}
    preds = {}
    clean_models = {}
    for name, groups in FEATURE_SETS.items():
        clean_models[name] = {}
        res = crossval(dev, groups, models=clean_models[name])
        preds[name] = res
        results[name] = summarise(res)
        print(f"{name:12s} kappa {results[name]['kappa']:.3f} {results[name]['kappa_ci']}  macroF1 {results[name]['macro_f1']:.3f}", flush=True)
    report["feature_sets"] = results
    best = max(("time", "hr", "rr", "time+hr", "time+rr", "hr+rr", "time+hr+rr"), key=lambda k: results[k]["kappa"])
    report["best"] = best
    report["paired_kappa_diff_vs_best"] = {k: paired_diff(preds[best], preds[k]) for k in FEATURE_SETS if k != best}
    report["planned_paired_kappa_diff"] = {
        "add_rr_to_time": paired_diff(preds["time+rr"], preds["time"]),
        "add_hr_to_time_rr": paired_diff(preds["time+hr+rr"], preds["time+rr"]),
    }
    np.savez_compressed(args.out / "dev_predictions.npz",
                        **{f"{fs}|{n}": np.vstack([v[0], v[1]]) for fs, r in preds.items() for n, v in r.items()})

    # 2. Fixed three-input variant for sweeps covering both vital signals.
    def test_inputs_factory(seed, shift=0.0, **kw):
        def fn(name, night):
            rng = np.random.default_rng(zlib.crc32(f"{name}|{seed}".encode()))
            hr, rr = perturb(night, rng, **kw)
            return hr, rr, (shift if (rng.random() < 0.5) else -shift)
        return fn

    robust = {}
    sweep_name = "time+hr+rr"
    report["robustness_variant"] = sweep_name
    sweep_groups = FEATURE_SETS[sweep_name]
    for param, levels in SWEEPS.items():
        robust[param] = []
        for i, level in enumerate(levels):
            ks, fs = [], []
            for seed in range(1 if i == 0 else args.seeds):
                kw = {} if param == "onset_shift_min" else {param: level}
                sh = level if param == "onset_shift_min" else 0.0
                s = summarise(crossval(dev, sweep_groups, test_inputs=test_inputs_factory(seed, sh, **kw),
                                       models=clean_models[sweep_name]), boot=False)
                ks.append(s["kappa"]); fs.append(s["macro_f1"])
            robust[param].append({"level": level, "kappa": float(np.mean(ks)), "kappa_sd": float(np.std(ks)),
                                  "macro_f1": float(np.mean(fs))})
            print(f"robust {param}={level}: kappa {np.mean(ks):.3f}", flush=True)
    report["robustness_best"] = robust

    combined = {}
    for name, groups in FEATURE_SETS.items():
        ks, fs = [], []
        for seed in range(args.seeds):
            s = summarise(crossval(dev, groups, test_inputs=test_inputs_factory(seed, RADAR_LIKE_SHIFT, **RADAR_LIKE),
                                   models=clean_models[name]), boot=False)
            ks.append(s["kappa"]); fs.append(s["macro_f1"])
        combined[name] = {"kappa": float(np.mean(ks)), "kappa_sd": float(np.std(ks)), "macro_f1": float(np.mean(fs))}
        print(f"radar-like {name:12s} kappa {np.mean(ks):.3f}", flush=True)
    report["radar_like_test_only"] = combined

    trained = {}
    for name in (sweep_name, "time", "time+rr"):
        ks, fs = [], []
        for seed in range(args.seeds):
            tr = test_inputs_factory(seed + 100, RADAR_LIKE_SHIFT, **RADAR_LIKE)
            s = summarise(crossval(dev, FEATURE_SETS[name], test_inputs=test_inputs_factory(seed, RADAR_LIKE_SHIFT, **RADAR_LIKE), train_inputs=tr), boot=False)
            ks.append(s["kappa"]); fs.append(s["macro_f1"])
        trained[name] = {"kappa": float(np.mean(ks)), "kappa_sd": float(np.std(ks)), "macro_f1": float(np.mean(fs))}
        print(f"radar-like, trained with errors {name}: kappa {np.mean(ks):.3f}", flush=True)
    report["radar_like_train_and_test"] = trained

    # 3. once only: nights shared with the radar
    radar = pd.read_csv(RADAR_EPOCHS, low_memory=False)
    folds = json.loads(HR_FOLDS.read_text())["folds"]
    with np.load(HR_PREDICTIONS) as predicted:
        radar_data = {date: radar_inputs(date, held[date], radar, predicted, folds) for date in PAIRED_NIGHTS}
    report["paired_radar_input_summary"] = {
        date: {"onset_shift_min": d["onset_shift_min"],
               "network_windows": d["network_windows"], "common_hr_windows": d["common_hr_windows"],
               "matched_hr_mae_bpm": d["matched_hr_mae"],
               "coverage": {key: float(np.isfinite(signal).mean()) for key, signal in
                            {**d["hr"], "rr": d["rr"], "hr_matched": d["hr_common"]["classical"]}.items()},
               "hr_train_nights": folds[date]["train"]}
        for date, d in radar_data.items()
    }
    final = {}
    held_out = {}
    saved_predictions = {}
    for name in FEATURE_SETS:
        groups = FEATURE_SETS[name]
        x = np.vstack([night_features(v, groups)[v["stage"].to_numpy() >= 0] for v in dev.values()])
        y = np.concatenate([v["stage"].to_numpy()[v["stage"].to_numpy() >= 0] for v in dev.values()])
        model = Logistic.fit(x, y)
        final[name] = model
        rows = {}
        for date, night in held.items():
            keep = night["stage"].to_numpy() >= 0
            inputs = {"watch": {}}
            if date in radar_data:
                d = radar_data[date]
                hr_variants = {"radar": d["hr"]["classical"]}
                if "hr" in groups:
                    hr_variants.update({f"radar_{key}": value for key, value in d["hr"].items() if key != "classical"})
                    hr_variants.update({f"radar_matched_{key}": value for key, value in d["hr_common"].items()})
                for tag, hr in hr_variants.items():
                    inputs[f"{tag}|radar_onset"] = dict(hr=hr, rr=d["rr"], onset_shift_min=d["onset_shift_min"])
                    if "time" in groups:
                        inputs[f"{tag}|garmin_onset"] = dict(hr=hr, rr=d["rr"])
            for tag, kwargs in inputs.items():
                p = smooth(model.proba(night_features(night, groups, **kwargs))).argmax(1)
                rows[f"{date}|{tag}"] = (night["stage"].to_numpy()[keep], p[keep])
                saved_predictions[f"{name}|{date}|{tag}"] = p
        held_out[name] = {
            key: {"kappa": kappa(*v), "macro_f1": macro_f1(*v), "minutes": len(v[0])}
            for key, v in rows.items()
        }
        tags = sorted({key.split("|", 1)[1] for key in rows})
        for tag in tags:
            pairs = [rows[f"{date}|{tag}"] for date in PAIRED_NIGHTS]
            actual = np.concatenate([p[0] for p in pairs])
            estimated = np.concatenate([p[1] for p in pairs])
            held_out[name][f"paired|{tag}"] = {"kappa": kappa(actual, estimated),
                                             "macro_f1": macro_f1(actual, estimated),
                                             "minutes": len(actual), "nights": len(pairs)}
        print(f"paired {name} watch kappa {held_out[name]['paired|watch']['kappa']:.3f}", flush=True)
    report["radar_nights_heldout"] = held_out
    np.savez_compressed(args.out / "heldout_predictions.npz", **saved_predictions)
    report["final_coefficients_best"] = {"w": final[best].w.tolist(), "mean": final[best].mean.tolist(), "std": final[best].std.tolist()}

    (args.out / "results.json").write_text(json.dumps(report, indent=1, default=float))
    print("wrote", args.out / "results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
