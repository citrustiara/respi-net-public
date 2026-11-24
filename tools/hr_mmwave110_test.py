#!/usr/bin/env python
"""The sleep heart-rate network on mmWave-110: two TI IWR6843 radars, 110 people, ECG reference (inference only).

Parralejo et al. (Zenodo 18599983, CC BY 4.0): per participant four trials of 50-60 s -- lying (IWR6843ISK) and
sitting (IWR6843ISK-ODS), each at rest (with a short breath hold) and after exercise.  Released per trial: the range
FFT of every frame (10 frames/s, 8 virtual antennas x 64 bins of 0.317 m), frame time stamps and a Movesense ECG at
250 Hz on the same clock.

Radar path as ``tools/hr_60ghz_test.py`` (Barvik): first virtual antenna, unwrapped phase of the person's bin x
wavelength / 4 pi = displacement, here up-sampled 10 -> 20 Hz (``resample_poly``).  Two deviations, both forced by the
data and fixed before looking at any result:

* the person sits 0.3-0.6 m from the radar (the echo peaks in bin 1-2 in every trial checked), while the Barvik path
  searches 0.4-2.6 m and keeps the centre 3 bins from the edge (>= 0.95 m here); the bin that breathes most is
  searched in 0.3-1.3 m (bins 1-4);
* a bin is 0.317 m deep, more than the 7 A121 bins (3 cm) the network was trained on together.  Primary input: the
  person's bin given as all 7 bins (the network pools mean and max over bins, so this is the single-bin network).
  Secondary, as Barvik literally: the bin and its neighbours, 7 consecutive bins from bin 1 up (clamped at the edge).

The trials are 50 or 60 s; the network pools over time, so each trial is one window at its own length (a 60 s trial
is exactly the training window; a 50 s one is shorter -- no padding).  Reference: R-peaks of the ECG
(``respi_net.ecg``), 60 / mean valid RR over the radar's span (``hr_labels_for_windows``).

Scored: the final shared networks trained on the study participant's watch nights (without and with radar+ECG pretraining, 3
seeds averaged; never retrained here) and the plain spectral peak (0.7-2.0 Hz) of the person's bin.

    uv run --extra ml python tools/hr_mmwave110_test.py
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import pickle
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
import torch

from respi_net.ecg import detect_r_peaks, hr_labels_for_windows
from train_sleep_heart_rate import BINS, CLASSES, HR_MAX, HR_MIN, OUT_DIR as HR_DIR, make_model

DATA = ROOT / "data" / "external" / "mmwave110" / "extracted"
OUT = ROOT / "runs" / "hr_mmwave110"
FS = 20.0
FS_RADAR = 10.0
FS_ECG = 250.0
SEARCH_BINS = (1, 4)  # 0.32-1.27 m
SLEEP_RANGE = (45.0, 70.0)

_ALLOWED = {("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"), ("numpy", "dtype")}


class _ArraysOnly(pickle.Unpickler):
    """The range FFTs are pickled numpy arrays: refuse anything else (downloaded data, not code)."""

    def find_class(self, module: str, name: str):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused {module}.{name}")


def load_profile(folder: Path) -> tuple[np.ndarray, np.ndarray, pd.Series, dict]:
    frames, bins = _ArraysOnly(io.BytesIO(zlib.decompress((folder / "radar_rFFTs.zlib").read_bytes()))).load()
    stamps = pd.to_datetime(pd.read_csv(folder / "radar_timestamps.csv", header=None)[0])
    config = json.loads((folder / "radar_chirpConfig.json").read_text())
    return np.stack(frames)[:, 0, :], np.asarray(bins, float), stamps, config  # [frames, 64] first virtual antenna


def radar_inputs(profile: np.ndarray, wavelength_mm: float) -> tuple[np.ndarray, np.ndarray, int]:
    """(single-bin input [BINS, n], neighbour input [BINS, n], chosen bin) at 20 Hz, displacement in mm."""

    phase = np.unwrap(np.angle(profile), axis=0)
    f = np.fft.rfftfreq(len(phase), 1 / FS_RADAR)
    power = (np.abs(np.fft.rfft(phase - phase.mean(0), axis=0)) ** 2)[(f > 0.1) & (f < 0.6)].sum(0)
    lo, hi = SEARCH_BINS
    centre = lo + int(np.argmax(power[lo : hi + 1]))
    disp = resample_poly(phase - phase.mean(0), 2, 1, axis=0).T * wavelength_mm / (4 * np.pi)  # [64, n] at 20 Hz
    first = int(np.clip(centre - BINS // 2, 1, disp.shape[0] - BINS))
    single = np.repeat(disp[centre : centre + 1], BINS, axis=0)
    return single.astype(np.float32), disp[first : first + BINS].astype(np.float32), centre


def reference_hr(folder: Path, start: pd.Timestamp, end: pd.Timestamp) -> float:
    ecg = pd.read_csv(folder / "movesense_ecg.csv", parse_dates=["Timestamp"])
    t = (ecg["Timestamp"] - start).dt.total_seconds().to_numpy()
    mv = ecg["mV"].to_numpy(float)
    keep = np.isfinite(mv)
    t, mv = t[keep], mv[keep]
    peaks = detect_r_peaks(mv, FS_ECG)
    if len(peaks) < 10:
        return math.nan
    times = t[peaks]
    times = times[np.concatenate(([True], np.diff(times) > 0))]
    span = (end - start).total_seconds()
    return float(hr_labels_for_windows(times, np.array([0.0]), span)[0])


def network_bpm(model: torch.nn.Module, x: np.ndarray) -> float:
    """``train_sleep_heart_rate.predict`` for one window of any length (no crop): the peak of the distribution,
    refined by its neighbours."""

    with torch.no_grad():
        p = torch.softmax(model(torch.from_numpy(x[None])).float(), dim=1)[0].numpy()
    peak = int(p.argmax())
    lo, hi = max(peak - 2, 0), min(peak + 2, CLASSES - 1)
    w = p[lo : hi + 1]
    return HR_MIN + float(np.sum(np.arange(lo, hi + 1) * w) / max(w.sum(), 1e-9))


def spectral_peak(x: np.ndarray) -> float:
    centre = x[BINS // 2]
    n = len(centre)
    f = np.fft.rfftfreq(n, 1 / FS)
    band = (f >= 0.7) & (f <= 2.0)
    p = np.abs(np.fft.rfft((centre - centre.mean()) * np.hanning(n))) ** 2
    return float(f[band][p[band].argmax()] * 60.0)


def errors(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    d = pred - ref
    return {"n": int(len(d)), "mae": float(np.mean(np.abs(d))), "bias": float(np.mean(d)),
            "within_5_bpm": float(np.mean(np.abs(d) <= 5)),
            "r": float(np.corrcoef(pred, ref)[0, 1]) if len(d) > 2 and np.std(pred) > 0 else math.nan}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    torch.set_num_threads(1)
    models: dict[str, list[torch.nn.Module]] = {}
    for variant in ("shared", "shared-pre"):
        models[variant] = []
        for seed in (0, 1, 2):
            model = make_model("shared")
            model.load_state_dict(torch.load(HR_DIR / f"final_{variant}_s{seed}.pt", map_location="cpu"))
            model.eval()
            models[variant].append(model)
    rows = []
    for folder in sorted(DATA.glob("P*/*/*")):
        person, posture, state = folder.relative_to(DATA).parts
        profile, bins, stamps, config = load_profile(folder)
        single, neighbours, centre = radar_inputs(profile, 1000.0 * float(config["LAMBDA"]))
        ref = reference_hr(folder, stamps.iloc[0], stamps.iloc[-1])
        row = {"person": person, "posture": posture, "state": state, "seconds": len(profile) / FS_RADAR,
               "bin": centre, "bin_m": float(bins[centre]), "reference": ref,
               "spectral_peak": spectral_peak(single)}
        for variant, ms in models.items():
            row[variant] = float(np.mean([network_bpm(m, single) for m in ms]))
            row[f"{variant}_neighbours"] = float(np.mean([network_bpm(m, neighbours) for m in ms]))
        rows.append(row)
        print(f"{person} {posture:7s} {state:13s} bin {centre} ref {ref:6.1f}  net {row['shared-pre']:6.1f}  "
              f"spec {row['spectral_peak']:6.1f}", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "per_trial.csv", index=False)
    ok = df[np.isfinite(df["reference"])]
    methods = ["shared", "shared-pre", "shared_neighbours", "shared-pre_neighbours", "spectral_peak"]
    groups = {"all": ok, "rest": ok[ok["state"] == "Rest"], "post-exercise": ok[ok["state"] == "Post-exercise"],
              "lying": ok[ok["posture"] == "Lying"], "sitting": ok[ok["posture"] == "Sitting"]}
    for posture in ("Lying", "Sitting"):
        for state in ("Rest", "Post-exercise"):
            groups[f"{posture.lower()} {state.lower()}"] = ok[(ok["posture"] == posture) & (ok["state"] == state)]
    groups[f"reference {SLEEP_RANGE[0]:.0f}-{SLEEP_RANGE[1]:.0f} bpm"] = ok[ok["reference"].between(*SLEEP_RANGE)]
    groups[f"reference <= {HR_MAX} bpm"] = ok[ok["reference"] <= HR_MAX]
    result = {"trials": int(len(df)), "with_reference": int(len(ok)), "people": int(ok["person"].nunique()),
              "reference_median": float(ok["reference"].median()),
              "reference_iqr": [float(ok["reference"].quantile(0.25)), float(ok["reference"].quantile(0.75))],
              "reference_above_net_max": float(np.mean(ok["reference"] > HR_MAX)),
              "bins_chosen": {int(k): int(v) for k, v in ok["bin"].value_counts().sort_index().items()},
              "oracle_constant_mae": float(np.mean(np.abs(ok["reference"] - ok["reference"].median()))),
              "groups": {}}
    for name, g in groups.items():
        result["groups"][name] = {"reference_median": float(g["reference"].median()) if len(g) else math.nan,
                                  **{m: errors(g[m].to_numpy(), g["reference"].to_numpy()) for m in methods if len(g) > 2}}
        for m in ("shared", "shared-pre"):
            if len(g) > 2:
                result["groups"][name][m]["output_median"] = float(g[m].median())
                result["groups"][name][m]["output_iqr"] = [float(g[m].quantile(0.25)), float(g[m].quantile(0.75))]
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = [f"# mmWave-110: {result['with_reference']} of {result['trials']} trials with an ECG reference, "
             f"{result['people']} people; reference median {result['reference_median']:.1f} bpm "
             f"(IQR {result['reference_iqr'][0]:.0f}-{result['reference_iqr'][1]:.0f}), "
             f"{100 * result['reference_above_net_max']:.0f}% above the network's {HR_MAX} bpm; "
             f"oracle constant (reference median) MAE {result['oracle_constant_mae']:.2f}\n",
             "| group | n | ref median | method | MAE | bias | within 5 bpm % | r | output median |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, res in result["groups"].items():
        for m in methods:
            if m in res:
                e = res[m]
                out_med = f"{e['output_median']:.1f}" if "output_median" in e else ""
                lines.append(f"| {name} | {e['n']} | {res['reference_median']:.1f} | {m} | {e['mae']:.2f} | {e['bias']:+.2f} | "
                             f"{100 * e['within_5_bpm']:.0f} | {e['r']:.2f} | {out_med} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
