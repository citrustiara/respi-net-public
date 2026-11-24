#!/usr/bin/env python
"""ResSleepNet (Zhuang et al. 2025, Nat Commun 16:9334), released weights unchanged, on the study participant's A121 nights vs Garmin.

ResSleepNet stages a whole night (Wake / Light = N1+N2 / Deep = N3 / REM) from one respiratory effort trace: 1200
epochs of 30 s (10 h) x 1024 samples (34.13 Hz), as ``[1, 1228800, 1]``.  The paper (Methods): thoracic + abdominal
RIP summed, zero-phase Chebyshev II low-pass, linear resampling to 34.13 Hz, values truncated at 3 SD, z-scored, every
night brought to the same length; radar displacement (arctangent demodulation) through the same chain.  Code and the
weights (a Keras 2 TensorFlow checkpoint, Git LFS, 34.5 MB) are at github.com/zhuangzx1127/ResSleepNet, cloned into
``data/external/ressleepnet``; the training/data-loading code is not public, only the model and a demo.

What could and could not be matched, decided before any scoring:

* Filter.  The paper says the low-pass cuts at 8 Hz, but every demo input shipped with the weights (three PSG belts,
  one radar night) has its power fall ~40 dB between 0.7 and 1.0 Hz and nothing above.  The primary input copies the
  demo: zero-phase Chebyshev II (order 4 each way = 8th order, 20 dB each way = 40 dB) with its stop band from 1.0 Hz.
  The paper-literal 8 Hz filter is the ``paper_8hz`` variant.
* Drift.  The A121 phase drifts over a night (their radar pipeline cuts the night at movements and detrends each stable
  stretch by circle fitting); here the epoch-wise displacement increments are joined and a 0.1 Hz zero-phase
  Butterworth high-pass (order 2) removes the drift (the demo radar's spectrum lies ~30 dB under its peak below
  0.1 Hz; ours then ~23 dB, at 0.05 Hz high-pass only ~4 dB).
* Scaling.  The demo inputs are z-scored over the padded 1200 epochs (their valid part has SD sqrt(1200/valid)) and
  not flat-topped at 3 SD (1-2% of samples exceed 3, up to 23 SD): consistent with truncating the displacement at
  3 SD *before* the low-pass, then z-scoring the padded array.  Done the same way (truncating after the low-pass
  flattens the tops and leaves a -35 dB floor above 1 Hz; before it, -64 dB at 1 Hz, the demo radar -74 dB).
  Padding is zeros.  These input choices were fixed on the demo files' statistics and the inputs' spectra, before
  the network was run on any night and without the watch's stages.
* Polarity.  RIP rises on inhalation; the chest displacement of ``tools/build_sleep_epochs.chest_displacement`` does
  too ("inhale up", primary).  The breath-shape test cannot decide the demo radar's polarity, so ``flipped`` (x -1) is
  reported as well.
* Epochs.  Each row of ``data/processed/sleep_epochs/epochs.csv`` (the epochs and Garmin stages of our BiGRU) is one
  input epoch: the 30 s ending at its ``elapsed_s`` (the second half of the 60 s trend window, centred on the time
  Garmin's stage is read at), with the displacement of that row's own 3-bin gate.  A night longer than 10 h (a recorded session, 1351 epochs) is cut to the 1200 epochs centred on the watch's staged span.
* Which weights.  The repository has one checkpoint (``best_model``), not said whether belt-trained or radar-fine-
  tuned; the demo files with PSG labels are scored first as a loading check.

Steps (``infer`` runs in an isolated TensorFlow environment; nothing of the project is imported there):

    uv run python tools/ressleepnet_nights.py prepare
    uv run --no-project --python 3.11 --with "tensorflow==2.15.1" --with "numpy<2" --with scipy python -I tools/ressleepnet_nights.py infer
    uv run python tools/ressleepnet_nights.py score
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "data" / "external" / "ressleepnet"
OUT = ROOT / "runs" / "ressleepnet"
INPUTS = OUT / "inputs"
FS = 1024 / 30.0
EPOCHS, PER_EPOCH = 1200, 1024
STAGES = ("awake", "light", "deep", "rem")
VARIANTS = ("primary", "paper_8hz", "flipped")
DEMOS = {"radar-sleep-0089": "signal_radar", "huaian-sleep-0030": "signal_respi", "suzhou-sleep-0001": "signal_respi"}
DEMO_STAGE = np.array([0, 1, 1, 2, 2, 3])  # demo sleep_label: 0 W, 1 N1, 2 N2, 3 N3, 4 N4, 5 REM


# ---------------------------------------------------------------- prepare (project environment)


def _project_path() -> None:
    for path in (ROOT / "src", ROOT / "tools"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def effort_epochs(night, frame, variant: str) -> tuple[np.ndarray, np.ndarray]:
    """[n_epochs, 1024] effort trace (unscaled) and a valid mask, one row per epochs.csv row."""

    from scipy.signal import butter, cheby2, sosfiltfilt

    from build_sleep_epochs import NIGHT_DIR, chest_displacement

    with np.load(NIGHT_DIR / f"{night.stem}.npz") as raw:
        timestamps, distances, iq, target = raw["timestamp_ms"], raw["distances_m"], raw["iq"], raw["acconeer_target_m"]
    t_s = (timestamps - timestamps[0]) / 1000.0
    fs = float(1.0 / np.median(np.diff(t_s)))
    increments = np.zeros(len(t_s))
    valid = np.zeros(len(frame), dtype=bool)
    ends = frame["elapsed_s"].to_numpy(dtype=float)
    for k, end in enumerate(ends):
        lo, hi = np.searchsorted(t_s, [end - 30.0, end])
        if hi - lo < int(0.8 * 30 * fs):
            continue
        d = chest_displacement(iq[lo:hi], distances, target[lo:hi])  # mm, rising on inhale, own gate per epoch
        increments[lo + 1 : hi] = np.diff(d)  # the step across an epoch boundary (a possible gate change) is dropped
        valid[k] = True
    disp = np.cumsum(increments)
    disp = sosfiltfilt(butter(2, 0.1, "highpass", fs=fs, output="sos"), disp)
    used = np.zeros(len(t_s), dtype=bool)
    for k in np.flatnonzero(valid):
        used[slice(*np.searchsorted(t_s, [ends[k] - 30.0, ends[k]]))] = True
    centre, sd = float(np.mean(disp[used])), float(np.std(disp[used]))
    disp = np.clip(disp, centre - 3 * sd, centre + 3 * sd)  # truncated at 3 SD, then low-passed
    if variant == "paper_8hz":
        disp = sosfiltfilt(cheby2(8, 40, min(8.0, 0.45 * fs), "low", fs=fs, output="sos"), disp)
    else:
        disp = sosfiltfilt(cheby2(4, 20, 1.0, "low", fs=fs, output="sos"), disp)
    if variant == "flipped":
        disp = -disp
    grid = (ends[:, None] - 30.0) + np.arange(PER_EPOCH)[None, :] * (30.0 / PER_EPOCH)
    out = np.interp(grid.ravel(), t_s, disp).reshape(len(ends), PER_EPOCH)
    out[~valid] = 0.0
    return out, valid


def to_model_input(epochs: np.ndarray, valid: np.ndarray, start: int) -> tuple[np.ndarray, np.ndarray]:
    """Crop/pad (zeros) to 1200 epochs from ``start``, z-scored over the padded array as the demo inputs are."""

    x = np.zeros((EPOCHS, PER_EPOCH))
    is_data = np.zeros(EPOCHS, dtype=np.uint8)
    part = epochs[start : start + EPOCHS]
    x[: len(part)] = part
    is_data[: len(part)] = valid[start : start + EPOCHS]
    x = (x - x.mean()) / x.std()
    return x.astype(np.float32).ravel(), is_data


def prepare() -> None:
    _project_path()
    import pandas as pd

    from build_sleep_epochs import NIGHTS, OUT as EPOCHS_CSV

    epochs = pd.read_csv(EPOCHS_CSV, low_memory=False)
    INPUTS.mkdir(parents=True, exist_ok=True)
    meta = {}
    for night in NIGHTS:
        if night.garmin is None:
            continue
        frame = epochs[epochs["night"] == night.name].sort_values("elapsed_s").reset_index(drop=True)
        labels = frame["garmin_stage"].map({s: i for i, s in enumerate(STAGES)}).fillna(-1).to_numpy(dtype=int)
        staged = np.flatnonzero(labels >= 0)
        start = 0
        if len(frame) > EPOCHS:
            start = int(np.clip(round((staged.min() + staged.max() + 1) / 2 - EPOCHS / 2), 0, len(frame) - EPOCHS))
        y = np.full(EPOCHS, -1)
        part = labels[start : start + EPOCHS]
        y[: len(part)] = part
        for variant in VARIANTS:
            trace, valid = effort_epochs(night, frame, variant)
            x, is_data = to_model_input(trace, valid, start)
            np.savez_compressed(INPUTS / f"{night.name}_{variant}.npz", x=x, is_data=is_data, y=y)
        meta[night.name] = {"setup": night.setup, "epochs": int(len(frame)), "start": start, "valid_epochs": int(is_data.sum()),
                            "staged": int((labels >= 0).sum()), "staged_in_input": int((y >= 0).sum()),
                            "staged_and_valid": int(((y >= 0) & is_data.astype(bool)).sum())}
        print(night.name, meta[night.name], flush=True)
    (INPUTS / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- infer (isolated TensorFlow environment)


def load_model():
    import importlib.util

    import tensorflow as tf

    spec = importlib.util.spec_from_file_location("model_backup", REPO / "pretrained_model" / "model_backup.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # defines the Keras layers only (read before running)
    model = module.Sleep_NET(n_kernel=9)
    model(tf.zeros((1, EPOCHS * PER_EPOCH, 1)), training=False)  # build every variable, then restore
    status = model.load_weights(str(REPO / "pretrained_model" / "best_model" / "best_model"))
    status.assert_consumed()  # every checkpoint value went into a variable and every variable got one
    return model


def infer(threads: int) -> None:
    import scipy.io as sio
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    model = load_model()

    def run(x: np.ndarray) -> tuple[np.ndarray, float]:
        stages, ahi, _ = model(x.reshape(1, -1, 1).astype(np.float32), training=False)
        return np.asarray(stages)[0], float(np.asarray(ahi).ravel()[0])

    (OUT / "pred").mkdir(parents=True, exist_ok=True)
    for name, key in DEMOS.items():
        m = sio.loadmat(REPO / "data" / f"{name}.mat")
        probs, ahi = run(m[key].ravel())
        np.savez_compressed(OUT / "pred" / f"demo_{name}.npz", probs=probs, ahi=ahi, is_data=m["is_data"].ravel(),
                            y=DEMO_STAGE[m["sleep_label"].ravel().astype(int)], ahi_true=float(m["AHI"].squeeze()))
        print(f"demo {name}: done (AHI pred {ahi:.1f}, PSG {float(m['AHI'].squeeze()):.1f})", flush=True)
    for path in sorted(INPUTS.glob("*.npz")):
        with np.load(path) as data:
            probs, ahi = run(data["x"])
            np.savez_compressed(OUT / "pred" / path.name, probs=probs, ahi=ahi, is_data=data["is_data"], y=data["y"])
        print(f"{path.stem}: done (AHI pred {ahi:.1f})", flush=True)


# ---------------------------------------------------------------- score (project environment)


def score() -> None:
    _project_path()
    from sleep_stage_crossval import kappa, scores

    def stage_minutes(y: np.ndarray) -> np.ndarray:  # as tools/sleep_stage_sequence.stage_minutes
        return np.bincount(y[y >= 0], minlength=len(STAGES)) / 2.0

    def confusion(y: np.ndarray, p: np.ndarray) -> list[list[int]]:
        c = np.zeros((4, 4), dtype=int)
        np.add.at(c, (y, p), 1)
        return c.tolist()

    result: dict = {"demo": {}, "own": {}}
    for path in sorted((OUT / "pred").glob("demo_*.npz")):
        with np.load(path) as d:
            keep = d["is_data"].astype(bool)
            y, p = d["y"][keep], d["probs"][keep].argmax(1)
            result["demo"][path.stem[5:]] = {**scores(y, p), "epochs": int(keep.sum()), "ahi_pred": float(d["ahi"]),
                                            "ahi_psg": float(d["ahi_true"]), "confusion": confusion(y, p)}
    meta = json.loads((INPUTS / "meta.json").read_text())
    for variant in VARIANTS:
        pairs, per_night, minutes = [], {}, []
        for night in meta:
            with np.load(OUT / "pred" / f"{night}_{variant}.npz") as d:
                keep = (d["y"] >= 0) & d["is_data"].astype(bool)
                y, p = d["y"][keep], d["probs"][keep].argmax(1)
                ahi = float(d["ahi"])
            pairs.append((y, p))
            per_night[night] = {"kappa": kappa(y, p, 4), "accuracy": float(np.mean(y == p)), "epochs": int(keep.sum()), "ahi_pred": ahi,
                                "pred_share": (np.bincount(p, minlength=4) / len(p)).tolist()}
            minutes.append((stage_minutes(y), stage_minutes(p)))
        y_all = np.concatenate([a for a, _ in pairs]); p_all = np.concatenate([b for _, b in pairs])
        ref = np.array([m[0] for m in minutes]); pred = np.array([m[1] for m in minutes])
        corr = {s: float(np.corrcoef(ref[:, i], pred[:, i])[0, 1]) if ref[:, i].std() > 0 and pred[:, i].std() > 0 else math.nan
                for i, s in enumerate(STAGES)}
        result["own"][variant] = {**scores(y_all, p_all), "epochs": int(len(y_all)), "nights": len(pairs), "per_night": per_night,
                                  "confusion": confusion(y_all, p_all), "pred_share": (np.bincount(p_all, minlength=4) / len(p_all)).tolist(),
                                  "watch_share": (np.bincount(y_all, minlength=4) / len(y_all)).tolist(),
                                  "minutes_r": corr, "minutes_mae": {s: float(np.mean(np.abs(ref[:, i] - pred[:, i]))) for i, s in enumerate(STAGES)}}
    # Diagnosis (primary input): pooled kappa with the prediction shifted against the watch, and our own per-epoch
    # breathing features (tools/build_sleep_epochs.py) under either labelling.
    import pandas as pd

    from build_sleep_epochs import OUT as EPOCHS_CSV

    epochs = pd.read_csv(EPOCHS_CSV, low_memory=False)
    lags, frames = {}, []
    for lag in (-120, -60, -30, -10, 0, 10, 30, 60, 120):
        ys, ps = [], []
        for night in meta:
            with np.load(OUT / "pred" / f"{night}_primary.npz") as d:
                keep = (d["y"] >= 0) & d["is_data"].astype(bool)
                ys.append(d["y"][keep]); ps.append(np.roll(d["probs"].argmax(1), lag)[keep])
        lags[lag] = kappa(np.concatenate(ys), np.concatenate(ps), 4)
    for night, info in meta.items():
        frame = epochs[epochs["night"] == night].sort_values("elapsed_s").reset_index(drop=True)
        frame = frame.iloc[info["start"] : info["start"] + EPOCHS].copy()
        with np.load(OUT / "pred" / f"{night}_primary.npz") as d:
            frame["ressleepnet_stage"] = [STAGES[i] for i in d["probs"].argmax(1)[: len(frame)]]
        frames.append(frame[frame["garmin_stage"].isin(STAGES)])
    staged = pd.concat(frames)
    cols = ["breath_regularity", "breath_interval_cv", "rr_bpm", "breath_amp_mm", "motion_energy", "hr_bpm"]
    by_stage = {f"{who} {s}": {c: float(staged.loc[staged[col] == s, c].median()) for c in cols}
                for who, col in (("watch", "garmin_stage"), ("ResSleepNet", "ressleepnet_stage")) for s in STAGES}
    result["diagnosis"] = {"kappa_by_lag_epochs": lags, "feature_medians_by_stage": by_stage}
    ours = json.loads((ROOT / "runs" / "sleep_stage_sequence" / "ablation_own_with_nov12.json").read_text())
    ours = ours.get("own", ours)
    result["ours_bigru"] = {k: {kk: ours[k][kk] for kk in ("kappa", "accuracy", "minutes_r", "minutes_mae") if kk in ours[k]}
                            for k in ("time", "breath", "heart+breath+net+motion+time") if k in ours}
    result["paper_radar_vs_psg"] = {"kappa": 0.62, "accuracy": 0.7581}
    result["inputs"] = meta
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8")
    lines = ["### Loading check: the demo nights shipped with the weights (their PSG labels)\n",
             "| demo night | epochs | kappa | accuracy % | F1 W/L/D/R | AHI pred / PSG |", "|---|---|---|---|---|---|"]
    for name, row in result["demo"].items():
        f = row["f1"]
        lines.append(f"| {name} | {row['epochs']} | {row['kappa']:.3f} | {100 * row['accuracy']:.1f} | "
                     f"{f['awake']:.2f} / {f['light']:.2f} / {f['deep']:.2f} / {f['rem']:.2f} | {row['ahi_pred']:.1f} / {row['ahi_psg']:.1f} |")
    lines += ["", "### Own A121 nights vs Garmin (9 nights, pooled epochs)\n",
              "| model | kappa | accuracy % | F1 W/L/D/R | predicted share W/L/D/R % | minutes r W/L/D/R | minutes MAE W/L/D/R |",
              "|---|---|---|---|---|---|---|"]
    for variant, row in result["own"].items():
        f, r, m, s = row["f1"], row["minutes_r"], row["minutes_mae"], row["pred_share"]
        lines.append(f"| ResSleepNet, {variant} | {row['kappa']:.3f} | {100 * row['accuracy']:.1f} | "
                     f"{f['awake']:.2f} / {f['light']:.2f} / {f['deep']:.2f} / {f['rem']:.2f} | "
                     + " / ".join(f"{100 * v:.0f}" for v in s) + " | "
                     + " / ".join(f"{r[k]:.2f}" for k in STAGES) + " | " + " / ".join(f"{m[k]:.0f}" for k in STAGES) + " |")
    for name, row in result["ours_bigru"].items():
        r, m = row.get("minutes_r", {}), row.get("minutes_mae", {})
        lines.append(f"| our BiGRU, {name} | {row['kappa']:.3f} | {100 * row['accuracy']:.1f} | - | - | "
                     + " / ".join(f"{r.get(k, math.nan):.2f}" for k in STAGES) + " | " + " / ".join(f"{m.get(k, math.nan):.0f}" for k in STAGES) + " |")
    watch = result["own"]["primary"]["watch_share"]
    lines += ["", "Watch share W/L/D/R %: " + " / ".join(f"{100 * v:.0f}" for v in watch), "",
              "Kappa per night (primary): " + "; ".join(f"{n} {v['kappa']:.2f}" for n, v in result["own"]["primary"]["per_night"].items()),
              "", "Confusion (primary; rows watch W/L/D/R, columns ResSleepNet): " + str(result["own"]["primary"]["confusion"]),
              "", "Pooled kappa with ResSleepNet shifted by k epochs (primary): "
              + "; ".join(f"{k:+d}: {v:+.3f}" for k, v in result["diagnosis"]["kappa_by_lag_epochs"].items()),
              "", "### Our per-epoch breathing features (median) by stage, watch vs ResSleepNet labelling (primary)\n",
              "| labelling | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    lines += [f"| {name} | " + " | ".join(f"{row[c]:.3f}" for c in cols) + " |"
              for name, row in result["diagnosis"]["feature_medians_by_stage"].items()]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("prepare", "infer", "score"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    {"prepare": prepare, "infer": lambda: infer(args.threads), "score": score}[args.step]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
