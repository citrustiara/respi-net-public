#!/usr/bin/env python
"""One target TCN for the breathing phases: belt weights -> other people's radars -> own A121 as in the app.

Stages (each writes into ``runs/breath_phase/target_v1`` and logs there):

``prepare``   external runs at 20 Hz with the app's input filter (2 Hz, two future samples):
              VITALSENSE-120, Schellenberger 2020 and Shi 2020 with all phases from their reference
              (offline detector, 2 s shortest hold, holds merged -- the A121 belt label convention),
              mmWave-110 with only the button-marked breath holds labelled (everything else IGNORE).
              Each dataset is split by person (70/15/15, fixed seed) before any window is cut.
``a121``      the A121 belt sessions replayed through the app's live path (live range choice, 2 Hz with a
              buffer of two future samples), belt labels kept, the existing session splits kept.
``stage1``    continue the belt-pretrained TCN (compare_v1/pre_tcn_s0) on the external train people;
              epoch by live-decoder macro-F1 on the external validation people.
``stage2``    fine-tune on the A121 app-like train sessions, with external train windows mixed in;
              epoch by the mean live macro-F1 of the A121 validation session and the external validation people.
``compare``   candidate vs the current network on the held-out A121 sessions, identical buffered input,
              five-frame ticks and the same live decoder; external test people as well.

    .venv/bin/python tools/phase_target_tcn.py prepare
"""

from __future__ import annotations

import argparse
import io
import json
import math
import pickle
import sys
import time
import zlib
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt

from respi_net.breath_phases import IGNORE, merge_holds
from respi_net.nn_dataset import LabelledRun, load_run, save_run
from respi_net.phase_baseline import detect_phases
from respi_net.chest_signal import light_filter

OUT = ROOT / "runs" / "breath_phase" / "target_v1"
RUNS_EXT = OUT / "runs_external"
RUNS_A121 = OUT / "runs_a121"
FS = 20.0
HOLD = 1
BELT_MIN_HOLD_S = 2.0
SPLIT_SEED = 20261118
LOOKAHEAD = 2  # future samples the buffered filter waits for
HISTORY = 99  # past samples in the buffered filter window (as the replay test)
MMWAVE = ROOT / "data" / "external" / "mmwave110" / "extracted"
MMWAVE_TRIM_S = 1.0  # button markers are approximate: drop this much at each end of a hold
MMWAVE_MAX_SHIFT_S = 3.0


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------------------------- filters

_SOS = butter(2, 2.0, btype="lowpass", fs=FS, output="sos")


def buffered_filter(x: np.ndarray, history: int = HISTORY, lookahead: int = LOOKAHEAD) -> np.ndarray:
    """Per sample i: zero-phase 2 Hz low-pass of x[i-history : i+lookahead+1], value at i (what the app has
    once sample i+lookahead arrived).  The last ``lookahead`` samples never become available."""

    x = np.asarray(x, dtype=float)
    out = np.empty(max(len(x) - lookahead, 0))
    for i in range(len(out)):
        lo = max(0, i - history)
        window = x[lo : i + lookahead + 1]
        pad = min(9, len(window) - 1)
        out[i] = sosfiltfilt(_SOS, window, padlen=pad)[i - lo] if len(window) > 1 else window[0]
    return out


def split_people(people: list[str], seed: int = SPLIT_SEED, fractions=(0.70, 0.15)) -> dict[str, str]:
    people = sorted(set(people))
    rng = np.random.default_rng(seed)
    rng.shuffle(people)
    n = len(people)
    n_train = int(round(fractions[0] * n))
    n_val = max(1, int(round(fractions[1] * n)))
    out = {}
    for k, p in enumerate(people):
        out[p] = "train" if k < n_train else "val" if k < n_train + n_val else "test"
    return out


# ------------------------------------------------------------------------- external, all phases

def _band(x):
    return sosfiltfilt(butter(2, (0.08, 0.8), "bandpass", fs=FS, output="sos"), x - np.mean(x))


def lag_and_corr(radar: np.ndarray, reference: np.ndarray, max_s: float = 1.5) -> tuple[int, float]:
    a, b = _band(radar), _band(reference)
    best, best_c = 0, -np.inf
    for k in range(-int(max_s * FS), int(max_s * FS) + 1):
        aa = a[max(0, -k) : len(a) - max(0, k)]
        bb = b[max(0, k) : len(b) - max(0, -k)]
        c = abs(np.dot(aa, bb)) / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-12)
        if c > best_c:
            best, best_c = k, c
    aa = a[max(0, -best) : len(a) - max(0, best)]
    bb = b[max(0, best) : len(b) - max(0, -best)]
    return best, float(np.corrcoef(aa, bb)[0, 1])


def external_recordings() -> list[dict]:
    import breath_external_test as ext
    import breath_external_vitalsense as vs

    recs = vs.recordings() + ext.recordings()
    return recs


def prepare_external(recs: list[dict], min_corr: float = 0.3) -> tuple[list[dict], list[dict]]:
    """Reference-labelled runs; the radar is turned with the reference's sign (labels need it anyway)."""

    kept, dropped = [], []
    for r in recs:
        ref = light_filter(r["reference"] if r["reference_up_is_inhale"] else -r["reference"], FS)
        radar = np.asarray(r["radar"], float)
        lag, corr = lag_and_corr(light_filter(radar, FS), ref)
        info = {"dataset": r["dataset"], "person": f"{r['dataset']}_{r['person']}", "scenario": r["scenario"],
                "lag_s": lag / FS, "corr": corr, "seconds": len(radar) / FS}
        if abs(corr) < min_corr:
            dropped.append({**info, "reason": f"|corr| {abs(corr):.2f} < {min_corr}"})
            continue
        sign = 1.0 if corr > 0 else -1.0
        ref = np.roll(ref, -lag)
        labels = merge_holds(detect_phases(ref, FS, min_hold_s=BELT_MIN_HOLD_S)).astype(np.int8)
        if lag > 0:
            labels[-lag:] = IGNORE
        elif lag < 0:
            labels[:-lag] = IGNORE
        chest = buffered_filter(sign * radar)
        labels = labels[: len(chest)]
        feats = np.vstack([chest, np.gradient(chest) * FS, np.zeros_like(chest)]).astype(np.float32)
        run_id = f"{r['dataset']}_{r['person']}_{r['scenario']}".replace("/", "-").replace(" ", "-")
        kept.append({**info, "run": LabelledRun(run_id, info["person"], info["person"], FS, np.arange(len(chest)) / FS,
                                                feats, labels, {"dataset": r["dataset"], "scenario": r["scenario"],
                                                                "lag_s": lag / FS, "corr": corr, "radar_sign": sign,
                                                                "label_origin": "reference, offline detect_phases (min hold 2 s), holds merged",
                                                                "filter": "2 Hz, buffer of 2 future samples"})})
    return kept, dropped


# ----------------------------------------------------------------------------------- mmWave-110

_ALLOWED = {("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"), ("numpy", "dtype")}


class _ArraysOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused {module}.{name}")


def mmwave_trial(folder: Path) -> dict | None:
    frames, _bins = _ArraysOnly(io.BytesIO(zlib.decompress((folder / "radar_rFFTs.zlib").read_bytes()))).load()
    profile = np.stack(frames)[:, 0, :]
    stamps = pd.to_datetime(pd.read_csv(folder / "radar_timestamps.csv", header=None)[0])
    config = json.loads((folder / "radar_chirpConfig.json").read_text())
    marks = pd.read_csv(folder / "non_breathing_ts.csv", header=None, index_col=0)[1]
    begin, end = pd.Timestamp(marks["begin"]), pd.Timestamp(marks["end"])
    fs_r = 1.0 / np.median(np.diff(stamps.to_numpy()).astype("timedelta64[ns]").astype(float) / 1e9)
    phase = np.unwrap(np.angle(profile), axis=0)
    f = np.fft.rfftfreq(len(phase), 1 / fs_r)
    power = (np.abs(np.fft.rfft(phase - phase.mean(0), axis=0)) ** 2)[(f > 0.1) & (f < 0.6)].sum(0)
    centre = 1 + int(np.argmax(power[1:5]))
    wavelength_mm = float(config["LAMBDA"]) * 1e3 if "LAMBDA" in config else 299792458.0 / float(config["START_FREQ"]) * 1e3
    disp = (phase[:, centre] - phase[:, centre].mean()) * wavelength_mm / (4 * np.pi)
    t = (stamps - stamps.iloc[0]).dt.total_seconds().to_numpy()
    grid = np.arange(0, t[-1], 1 / FS)
    radar = np.interp(grid, t, disp)
    b0 = (begin - stamps.iloc[0]).total_seconds()
    e0 = (end - stamps.iloc[0]).total_seconds()
    return {"radar": radar, "begin_s": b0, "end_s": e0, "fs_radar": fs_r, "bin": centre, "wavelength_mm": wavelength_mm}


def mmwave_alignment(radar: np.ndarray, b0: float, e0: float) -> tuple[float, float]:
    """Shift of the button span (within +-3 s) that makes it stillest, and the motion ratio inside/outside."""

    x = light_filter(radar, FS)
    v = np.abs(np.gradient(x) * FS)
    v_s = pd.Series(v).rolling(int(FS), center=True, min_periods=1).mean().to_numpy()
    best, best_ratio = 0.0, np.inf
    out_level = np.median(v_s)
    for shift in np.arange(-MMWAVE_MAX_SHIFT_S, MMWAVE_MAX_SHIFT_S + 1e-9, 0.1):
        a, b = int((b0 + shift) * FS), int((e0 + shift) * FS)
        if a < 0 or b > len(v_s) or b - a < int(3 * FS):
            continue
        ratio = float(np.mean(v_s[a:b]) / (out_level + 1e-12))
        if ratio < best_ratio:
            best, best_ratio = float(shift), ratio
    a, b = int((b0 + best) * FS), int((e0 + best) * FS)
    outside = np.r_[v_s[: max(a, 0)], v_s[b:]]
    ratio = float(np.mean(v_s[a:b]) / (np.mean(outside) + 1e-12)) if len(outside) else np.inf
    return best, ratio


def prepare_mmwave(max_ratio: float = 0.5, min_hold_s: float = 4.0) -> tuple[list[dict], list[dict]]:
    from breath_external_test import radar_polarity

    kept, dropped = [], []
    for path in sorted(MMWAVE.glob("P*/*/Rest/non_breathing_ts.csv")):
        folder = path.parent
        person = folder.parts[-3]
        posture = folder.parts[-2]
        try:
            tr = mmwave_trial(folder)
        except Exception as exc:  # noqa: BLE001 -- report and go on
            dropped.append({"person": person, "posture": posture, "reason": f"read error {exc}"})
            continue
        shift, ratio = mmwave_alignment(tr["radar"], tr["begin_s"], tr["end_s"])
        info = {"dataset": "mmwave110", "person": f"mmwave110_{person}", "scenario": posture, "button_hold_s": tr["end_s"] - tr["begin_s"],
                "shift_s": shift, "motion_ratio": ratio, "fs_radar": tr["fs_radar"], "bin": tr["bin"], "seconds": len(tr["radar"]) / FS}
        a = tr["begin_s"] + shift + MMWAVE_TRIM_S
        b = tr["end_s"] + shift - MMWAVE_TRIM_S
        if b - a < min_hold_s or ratio > max_ratio or abs(shift) >= MMWAVE_MAX_SHIFT_S - 0.15 or tr["begin_s"] < 0 or tr["end_s"] > len(tr["radar"]) / FS:
            dropped.append({**info, "reason": f"hold {b - a:.1f} s, motion ratio {ratio:.2f}, shift {shift:+.1f} s"})
            continue
        chest_raw = light_filter(tr["radar"], FS)
        pol = radar_polarity(chest_raw) or 1
        chest = buffered_filter(pol * tr["radar"])
        labels = np.full(len(chest), IGNORE, dtype=np.int8)
        labels[int(round(a * FS)) : int(round(b * FS))] = HOLD
        feats = np.vstack([chest, np.gradient(chest) * FS, np.zeros_like(chest)]).astype(np.float32)
        run_id = f"mmwave110_{person}_{posture}"
        kept.append({**info, "run": LabelledRun(run_id, info["person"], info["person"], FS, np.arange(len(chest)) / FS, feats, labels,
                                                {"dataset": "mmwave110", "scenario": posture, "shift_s": shift, "motion_ratio": ratio,
                                                 "radar_sign": pol, "label_origin": "button-marked breath hold, shifted to the stillest span within +-3 s, 1 s trimmed at each end; rest IGNORE",
                                                 "filter": "2 Hz, buffer of 2 future samples"})})
    return kept, dropped


EDANAMI = ROOT / "data" / "external" / "edanami_sun"
EDANAMI_SEGMENT_S = 120.0
EDANAMI_MIN_CORR = 0.5


def prepare_edanami() -> tuple[list[dict], list[dict]]:
    """Edanami & Sun 2021: 24 GHz CW radar under the bed, BIOPAC belt on the abdomen (rises on inhale), 1 kHz.
    The I/Q circle fit flips the displacement's sign in parts of a recording, so every 120 s segment is demodulated
    on its own and turned with the reference's sign; segments that agree less than |r| 0.5 are dropped.  One lag per
    subject (whole recording, within +-1.5 s)."""

    from build_radar_ecg_windows import displacement_mm

    kept, dropped = [], []
    for path in sorted(EDANAMI.glob("subject*.csv")):
        person = path.stem
        df = pd.read_csv(path, skiprows=22, usecols=[0, 1, 2, 4])
        i100 = resample_poly(df.iloc[:, 1].to_numpy(float), 1, 10)
        q100 = resample_poly(df.iloc[:, 2].to_numpy(float), 1, 10)
        ref = resample_poly(df.iloc[:, 3].to_numpy(float) - df.iloc[:, 3].mean(), 1, 50)
        ref = light_filter(ref, FS)
        whole = resample_poly(displacement_mm(i100, q100), 1, 5)
        n_all = min(len(whole), len(ref))
        lag, corr_all = lag_and_corr(light_filter(whole[:n_all], FS), ref[:n_all])
        ref_al = np.roll(ref, -lag)
        seg100 = int(EDANAMI_SEGMENT_S * 100)
        for k, start in enumerate(range(0, len(i100) - seg100 + 1, seg100)):
            disp = resample_poly(displacement_mm(i100[start : start + seg100], q100[start : start + seg100]), 1, 5)
            a = int(start / 100 * FS)
            r_seg = ref_al[a : a + len(disp)]
            n = min(len(disp), len(r_seg))
            disp, r_seg = disp[:n], r_seg[:n]
            c = float(np.corrcoef(_band(light_filter(disp, FS)), _band(r_seg))[0, 1])
            info = {"dataset": "edanami_sun", "person": f"edanami_sun_{person}", "scenario": f"seg{k}", "lag_s": lag / FS,
                    "corr": c, "seconds": n / FS}
            if abs(c) < EDANAMI_MIN_CORR:
                dropped.append({**info, "reason": f"|corr| {abs(c):.2f} < {EDANAMI_MIN_CORR}"})
                continue
            sign = 1.0 if c > 0 else -1.0
            labels = merge_holds(detect_phases(r_seg, FS, min_hold_s=BELT_MIN_HOLD_S)).astype(np.int8)
            if k == 0 and lag < 0:
                labels[:-lag] = IGNORE
            chest = buffered_filter(sign * disp)
            labels = labels[: len(chest)]
            feats = np.vstack([chest, np.gradient(chest) * FS, np.zeros_like(chest)]).astype(np.float32)
            run_id = f"edanami_sun_{person}_seg{k}"
            kept.append({**info, "run": LabelledRun(run_id, info["person"], info["person"], FS, np.arange(len(chest)) / FS, feats, labels,
                                                    {"dataset": "edanami_sun", "scenario": f"seg{k}", "lag_s": lag / FS, "corr": c,
                                                     "radar_sign": sign, "label_origin": "abdominal belt, offline detect_phases (min hold 2 s), holds merged",
                                                     "filter": "2 Hz, buffer of 2 future samples"})})
    return kept, dropped


def cmd_prepare(args) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    log("loading external recordings")
    recs = external_recordings()
    log(f"{len(recs)} recordings loaded")
    ext, dropped = prepare_external(recs)
    log(f"external: {len(ext)} kept, {len(dropped)} dropped")
    eda, eda_dropped = prepare_edanami()
    log(f"Edanami & Sun: {len(eda)} segments kept, {len(eda_dropped)} dropped")
    ext, dropped = ext + eda, dropped + eda_dropped
    mm, mm_dropped = prepare_mmwave()
    log(f"mmWave-110: {len(mm)} holds kept, {len(mm_dropped)} dropped")
    splits_people = {}
    for dataset in sorted({r["dataset"] for r in ext + mm}):
        people = [r["person"] for r in ext + mm if r["dataset"] == dataset]
        splits_people.update(split_people(people, seed=SPLIT_SEED + len(dataset)))
    rows = []
    for r in ext + mm:
        run = r["run"]
        split = splits_people[r["person"]]
        save_run(run, RUNS_EXT / f"{run.run_id}.npz")
        rows.append({k: v for k, v in r.items() if k != "run"} | {"run_id": run.run_id, "split": split,
                     "labelled_s": run.labelled_s, "hold_s": float(np.sum(run.labels == HOLD) / FS)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "external_runs.csv", index=False)
    pd.DataFrame(dropped + mm_dropped).to_csv(OUT / "external_dropped.csv", index=False)
    (OUT / "external_person_splits.json").write_text(json.dumps(splits_people, indent=1))
    summary = table.groupby(["dataset", "split"]).agg(runs=("run_id", "size"), people=("person", "nunique"),
                                                      minutes=("seconds", lambda s: round(s.sum() / 60, 1)),
                                                      labelled_min=("labelled_s", lambda s: round(s.sum() / 60, 1)),
                                                      hold_min=("hold_s", lambda s: round(s.sum() / 60, 1)))
    log("\n" + summary.to_string())
    summary.to_csv(OUT / "external_summary.csv")
    return 0



# ----------------------------------------------------------------------------- A121 as in the app

A121_RAW = ROOT / "data" / "raw" / "nn" / "a121_belt"
A121_RUNS = ROOT / "data" / "processed" / "breath_phases" / "a121_belt" / "runs"
FINETUNE_V1 = ROOT / "data" / "processed" / "breath_phases" / "dataset_finetune_v1.npz"
CHUNK = 5  # frames per GUI tick


GUIDED_RUNS = ROOT / "data" / "processed" / "breath_phases" / "runs"
GUIDED_RAW = {"a121_2m_": ROOT / "data" / "raw" / "a121" / "guided" / "guided_foil2m_2001-09-07_20-00-12",
              "a121_run_": ROOT / "data" / "raw" / "hb100_a121" / "guided" / "hb100_a121_range_2001-09-07_14-33-43"}


def a121_splits() -> dict[str, str]:
    """The fixed split of dataset_finetune_v1 for the real A121 runs (belt sessions and on-command runs; copies
    left out)."""

    with np.load(FINETUNE_V1, allow_pickle=False) as d:
        runs = json.loads(str(d["meta"]))["runs"]
    out = {}
    for name, info in runs.items():
        if "__" in name:
            continue
        if name.startswith("a121_belt_") and (A121_RUNS / f"{name}.npz").exists():
            out[name] = info["split"]
        elif (name.startswith("a121_2m_") or name.startswith("a121_run_")) and (GUIDED_RUNS / f"{name}.npz").exists():
            out[name] = info["split"]
    return out


def raw_csv_for(name: str) -> Path:
    if name.startswith("a121_belt_"):
        return A121_RAW / name.removeprefix("a121_belt_") / "a121.csv"
    if name.startswith("a121_2m_"):
        step = int(name.split("_")[2])
        hits = sorted(GUIDED_RAW["a121_2m_"].glob(f"condition_*_run_{step:02d}_*.csv"))
    else:
        step = int(name.split("_")[2])
        hits = sorted(GUIDED_RAW["a121_run_"].glob(f"run_{step:02d}_*_a121.csv"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{name}: {hits}")
    return hits[0]


def original_run(name: str) -> LabelledRun:
    return load_run((A121_RUNS if name.startswith("a121_belt_") else GUIDED_RUNS) / f"{name}.npz")


def app_buffered_trace(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Raw A121 rows through the app's live processor (live range choice), the chest re-filtered per bin with
    a zero-phase 2 Hz low-pass over the last 100 frames plus two future frames, combined with the live
    selector's bins and weights (as runs/.../replay-bufor/replay.py).  Returns times, chest_mm, echo_db
    for frames 0..n-3 (the last two never get their future samples)."""

    from respi_net.a121 import A121_CAPTURE_COLUMNS
    from respi_net.a121_vitals import A121_CHEST_SIGN, PHASE_TO_MM, A121LiveTraceProcessor

    class Recorder(A121LiveTraceProcessor):
        def __init__(self):
            super().__init__(chest_lookahead=0)  # records raw phases; the buffered filter is applied below
            self.records = []

        def _candidate_indices(self, selected_idx, gate_half_width_m, use_gating, **kw):
            self._cand = super()._candidate_indices(selected_idx, gate_half_width_m, use_gating, **kw)
            return self._cand

        def _iir_step(self, x, b, a, x_hist, y_hist):
            if b is self.b_chest and b is not None:
                idx = self._cand.copy()
                w = np.maximum(self.lp_filt_ampl[idx].astype(float), 0)
                w = w / (w.sum() + 1e-12)
                if len(idx) > 1:
                    pos = np.flatnonzero(idx == self.selected_index)
                    if len(pos):
                        w *= 0.35
                        w[pos[0]] += 0.65
                        w /= w.sum() + 1e-12
                self.records.append((np.asarray(x, float).copy(), idx, w, self.selected_index))
            return super()._iir_step(x, b, a, x_hist, y_hist)

    df = pd.read_csv(csv_path)
    session = csv_path.parent.name + "/" + csv_path.name
    d = df.reindex(columns=A121_CAPTURE_COLUMNS)
    rows = d.astype(object).where(d.notna(), None).values.tolist()
    targets = pd.to_numeric(df["AcconeerTargetDistance_m"], errors="coerce").to_numpy(float) if "AcconeerTargetDistance_m" in df else np.full(len(df), np.nan)
    proc = Recorder()
    times, echo, causal_chest, seen = [], [], [], 0
    for i in range(0, len(rows), CHUNK):
        t = targets[min(i + CHUNK, len(rows)) - 1]
        ok = bool(np.isfinite(t) and t > 0)
        result = proc.process_rows(rows[i : i + CHUNK], target_distance_m=float(t) if ok else None, use_gating=ok)
        n = proc.processed_count - seen
        seen = proc.processed_count
        if result is not None and n > 0:
            times.extend(result.times_s[-n:])
            echo.extend(result.echo_db[-n:])
            causal_chest.extend(result.chest_mm[-n:])
    rec = proc.records
    if not (len(rec) == len(times) == seen):
        raise ValueError(f"{session}: {len(rec)} filter calls, {len(times)} frames, {seen} processed")
    xs = np.stack([r[0] for r in rec])
    filtered, offset, prev = [], 0.0, None
    for i in range(len(xs) - LOOKAHEAD):
        lo = max(0, i - HISTORY)
        window = xs[lo : i + LOOKAHEAD + 1]
        pad = min(9, len(window) - 1)
        z = sosfiltfilt(_SOS, window, axis=0, padlen=pad)[i - lo] if len(window) > 1 else window[0]
        _, idx, w, selected = rec[i]
        v = float(np.sum(z[idx] * w)) * A121_CHEST_SIGN * PHASE_TO_MM
        if prev is not None and selected != prev:
            offset = filtered[-1] - v
        filtered.append(v + offset)
        prev = selected
    n = len(filtered)
    info = {"fs": float(proc.fs), "frames_raw": seen, "bin_changes": int(sum(rec[i][3] != rec[i - 1][3] for i in range(1, len(rec))))}
    return np.asarray(times[:n]), np.asarray(filtered), np.asarray(echo[:n]), info


def cmd_a121(args) -> int:
    splits = a121_splits()
    RUNS_A121.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, split in sorted(splits.items()):
        out = RUNS_A121 / f"{name}.npz"
        original = original_run(name)
        if not out.exists():
            times, chest, echo, info = app_buffered_trace(raw_csv_for(name))
            if abs(len(chest) + LOOKAHEAD - len(original.labels)) > 2:
                raise ValueError(f"{name}: {len(chest) + LOOKAHEAD} app frames vs {len(original.labels)} labels")
            n = min(len(chest), len(original.labels))
            feats = np.vstack([chest[:n], np.gradient(chest[:n]) * original.fs, echo[:n]]).astype(np.float32)
            run = LabelledRun(name, original.group, original.subject, original.fs, times[:n], feats, original.labels[:n].copy(),
                              {**original.meta, "features": "app replay: live range choice, 2 Hz with two future samples", **info})
            save_run(run, out)
            log(f"{name}: {n} frames ({split})")
        run = load_run(out)
        holds = int(np.count_nonzero(np.diff(np.r_[0, (run.labels == HOLD).astype(int)]) == 1))
        rows.append({"run_id": name, "split": split, "subject": run.subject, "minutes": round(len(run.labels) / run.fs / 60, 2), "holds": holds})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "a121_runs.csv", index=False)
    log("\n" + table.to_string())
    return 0


# ------------------------------------------------------------------------------------- training

INIT = ROOT / "runs" / "breath_phase" / "compare_v1" / "pre_tcn_s0" / "model.pt"
CURRENT = ROOT / "runs" / "breath_phase" / "compare_v1" / "pretrain_tcn_s0" / "model.pt"


def windows(runs: list[LabelledRun], stride_s: float, seed: int = 0):
    from respi_net.nn_dataset import make_windows

    if not runs:
        return np.zeros((0, 3, int(60 * FS)), np.float32), np.zeros((0, int(60 * FS)), np.int64), []
    from dataclasses import replace

    # a few on-command runs report 19.90 Hz from their first time stamps; their frames are 50.09 ms apart, i.e. the
    # same 20 Hz stream (the live network accepts it too), so they are windowed on the 20 Hz grid
    runs = [replace(r, fs=FS) if abs(r.fs - FS) / FS < 0.01 else r for r in runs]
    w = make_windows(runs, window_s=60.0, stride_s=stride_s, warmup_s=20.0, min_labelled_fraction=0.05)
    return w["X"].astype(np.float32), w["y"].astype(np.int64), list(w["run_id"])


def live_macro_f1(model, X, y, smoother) -> tuple[float, dict]:
    import torch
    import train_breath_phase_model as T
    from respi_net.phase_metrics import score_phases

    if not len(X):
        return float("nan"), {}
    lp, _ = T.forward_split(model, X, torch.device("cpu"), 64)
    path = T.online_windows(lp, FS, smoother)
    s = score_phases(y.ravel(), path.ravel())
    return s.macro_f1, {"accuracy": s.accuracy, "macro_f1": s.macro_f1,
                        "f1": {k: v["f1"] for k, v in s.per_class.items() if v["support"]}}


def train_stage(name: str, init: Path, X_tr, y_tr, val_sets: dict, *, epochs: int, patience: int, lr: float,
                class_weight_power: float = 1.0, seed: int = 0) -> Path:
    """AdamW, masked weighted cross-entropy, augmentation as the original training; the best epoch is the one with
    the highest mean live-decoder macro-F1 over ``val_sets`` (name -> (X, y))."""

    import torch
    import train_breath_phase_model as T
    from respi_net.phase_model import load_checkpoint, save_checkpoint

    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model, info = load_checkpoint(init)
    smoother = {k: info["decoding"][k] for k in T.SMOOTHER_KEYS}
    weight = T.class_weights(y_tr, power=class_weight_power)
    log(f"{name}: {len(X_tr)} train windows; class weights {np.round(weight, 3).tolist()}; val sets "
        + ", ".join(f"{k} {len(v[0])}" for k, v in val_sets.items()))
    weight_t = torch.as_tensor(weight, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    max_shift = int(round(1.0 * FS))
    history, best, best_epoch, since = [], -np.inf, 0, 0
    best_state = None
    for epoch in range(0, epochs + 1):
        started = time.perf_counter()
        loss_sum, batches = 0.0, 0
        if epoch > 0:  # epoch 0 = the starting weights, scored only
            model.train()
            order = rng.permutation(len(X_tr))
            for start in range(0, len(order), 32):
                b = order[start : start + 32]
                x = torch.from_numpy(X_tr[b])
                y = torch.from_numpy(y_tr[b])
                x, y = T.augment_batch(x, y, gen, amplitude_channels=(0, 1), scale_range=(0.7, 1.4), max_shift=max_shift)
                if not bool((y != IGNORE).any()):
                    continue
                loss = T.masked_cross_entropy(model(x), y, weight_t)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                loss_sum += loss.item()
                batches += 1
        model.eval()
        scores = {k: live_macro_f1(model, X, y, smoother) for k, (X, y) in val_sets.items()}
        crit = float(np.nanmean([v[0] for v in scores.values()]))
        row = {"epoch": epoch, "train_loss": loss_sum / batches if batches else float("nan"), "criterion": crit,
               **{f"{k}_macro_f1": v[0] for k, v in scores.items()},
               **{f"{k}_accuracy": v[1].get("accuracy") for k, v in scores.items()},
               **{f"{k}_f1_hold": v[1].get("f1", {}).get("hold") for k, v in scores.items()},
               "seconds": round(time.perf_counter() - started, 1)}
        improved = epoch > 0 and crit > best + 1e-4
        if improved:
            best, best_epoch, since = crit, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch > 0:
            since += 1
        row["best"] = improved
        history.append(row)
        log(f"{name} epoch {epoch}: " + " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items() if k != "epoch"))
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        if epoch > 0 and since >= patience:
            break
    model.load_state_dict(best_state)
    ckpt = folder / "model.pt"
    save_checkpoint(ckpt, model, channels=["chest", "velocity", "echo_db"], fs=FS, decoding=info["decoding"],
                    class_names=info.get("class_names", ["exhale", "hold", "inhale", "noise"]),
                    run={"stage": name, "init": str(init), "best_epoch": best_epoch, "lr": lr,
                         "class_weight_power": class_weight_power, "criterion": "mean live macro-F1 over " + ", ".join(val_sets),
                         "val_sets": list(val_sets), "seed": seed})
    (folder / "metrics.json").write_text(json.dumps({"best_epoch": best_epoch, "best_criterion": best,
                                                     "class_weights": weight.tolist(), "history": history}, indent=1, default=float))
    log(f"{name}: best epoch {best_epoch}, criterion {best:.4f} -> {ckpt}")
    return ckpt


def external_runs_by_split() -> dict[str, list[LabelledRun]]:
    table = pd.read_csv(OUT / "external_runs.csv")
    out = {"train": [], "val": [], "test": []}
    for r in table.itertuples():
        out[r.split].append(load_run(RUNS_EXT / f"{r.run_id}.npz"))
    return out


def cmd_stage1(args) -> int:
    import torch

    torch.set_num_threads(args.threads)
    ext = external_runs_by_split()
    X_tr, y_tr, _ = windows(ext["train"], stride_s=10.0)
    full = [r for r in ext["val"] if r.meta.get("dataset") != "mmwave110"]
    holds = [r for r in ext["val"] if r.meta.get("dataset") == "mmwave110"]
    Xv, yv, _ = windows(full, stride_s=20.0)
    val = {"external_val": (Xv, yv)}
    train_stage("stage1_external", INIT, X_tr, y_tr, val, epochs=args.epochs, patience=4, lr=3e-4)
    return 0


def cmd_stage2(args) -> int:
    import torch

    torch.set_num_threads(args.threads)
    splits = a121_splits()
    a121 = {s: [load_run(RUNS_A121 / f"{n}.npz") for n, sp in splits.items() if sp == s] for s in ("train", "val", "test")}
    Xa, ya, _ = windows(a121["train"], stride_s=5.0)
    Xav, yav, _ = windows(a121["val"], stride_s=5.0)
    ext = external_runs_by_split()
    Xe, ye, _ = windows(ext["train"], stride_s=10.0)
    rng = np.random.default_rng(7)
    pick = rng.choice(len(Xe), size=min(len(Xe), len(Xa)), replace=False)  # rehearsal 1:1
    full = [r for r in ext["val"] if r.meta.get("dataset") != "mmwave110"]
    Xev, yev, _ = windows(full, stride_s=20.0)
    X_tr = np.concatenate([Xa, Xe[pick]])
    y_tr = np.concatenate([ya, ye[pick]])
    log(f"stage2: A121 train {len(Xa)} windows + external rehearsal {len(pick)}; A121 val {len(Xav)}")
    train_stage("stage2_a121", OUT / "stage1_external" / "model.pt", X_tr, y_tr,
                {"a121_val": (Xav, yav), "external_val": (Xev, yev)}, epochs=args.epochs, patience=5, lr=1e-4)
    return 0



# -------------------------------------------------------------------------------------- compare

WARMUP_S = 20.0
WAIT_FRAMES = LOOKAHEAD + 1  # a frame's phase needs two future samples for the filter and one more for the velocity
MIN_FALSE_HOLD_S = 1.0


def segments(labels: np.ndarray, cls: int) -> list[tuple[int, int]]:
    m = np.r_[False, labels == cls, False]
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def hold_events(y: np.ndarray, p: np.ndarray, fs: float) -> dict:
    """Reference holds found (>= half of the hold predicted as hold); predicted holds of >= 1 s touching no reference
    hold are false."""

    ref = segments(y, HOLD)
    found = sum(int(np.mean(p[a:b] == HOLD) >= 0.5) for a, b in ref)
    pred = [(a, b) for a, b in segments(p, HOLD) if (b - a) / fs >= MIN_FALSE_HOLD_S]
    ref_mask = np.zeros(len(y), bool)
    for a, b in ref:
        ref_mask[a:b] = True
    known = y != IGNORE
    false = sum(int(not ref_mask[a:b].any() and known[a:b].mean() > 0.5) for a, b in pred)
    return {"reference_holds": len(ref), "found": int(found), "false_holds": int(false)}


def transition_delays(y: np.ndarray, p: np.ndarray, times: np.ndarray, fs: float, chunk: int = CHUNK) -> dict:
    """Every reference phase change matched to the nearest predicted change between the same two phases within 3 s.
    ``frame``: predicted frame minus reference frame.  ``shown``: when the change is on screen -- the predicted frame
    plus the three frames it waits for (two for the filter, one for the velocity), rounded up to the end of its
    five-frame tick -- minus the reference time."""

    true = np.flatnonzero((y[1:] != y[:-1]) & (y[1:] != IGNORE) & (y[:-1] != IGNORE)) + 1
    pred = np.flatnonzero((p[1:] != p[:-1]) & (p[1:] != IGNORE) & (p[:-1] != IGNORE)) + 1
    frame, shown = [], []
    for i in true:
        q = pred[(p[pred - 1] == y[i - 1]) & (p[pred] == y[i])]
        q = q[np.abs(q - i) <= 3 * fs]
        if not len(q):
            continue
        j = int(q[np.argmin(np.abs(q - i))])
        frame.append((j - i) / fs)
        avail = int(math.ceil((j + WAIT_FRAMES + 1) / chunk) * chunk - 1)
        shown.append((avail - i) / fs)
    return {"reference_changes": int(len(true)), "matched": int(len(frame)),
            "median_frame_s": float(np.median(frame)) if frame else None,
            "median_abs_frame_s": float(np.median(np.abs(frame))) if frame else None,
            "median_shown_s": float(np.median(shown)) if shown else None,
            "_frame": frame, "_shown": shown}


def live_path(checkpoint: Path, run: LabelledRun) -> np.ndarray:
    from respi_net.live_phases import LivePhaseNetwork

    net = LivePhaseNetwork(checkpoint)
    net.reset()
    out = [net.push(run.time_s[i : i + CHUNK], run.features[0][i : i + CHUNK], run.features[2][i : i + CHUNK])[1]
           for i in range(0, len(run.labels), CHUNK)]
    return np.concatenate(out)


def session_labels(y_full: np.ndarray, p: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Reference and prediction cut to a common length, warm-up and undecided frames set to IGNORE (no guard)."""

    n = min(len(y_full), len(p))
    y = y_full[:n].copy()
    p = p[:n]
    y[: int(WARMUP_S * fs)] = IGNORE
    y[p == IGNORE] = IGNORE
    return y, p


def score_session(y_full: np.ndarray, p: np.ndarray, fs: float) -> tuple[dict, np.ndarray, np.ndarray]:
    """Sample scores with the default boundary guard; hold events and change timing on the unguarded labels.

    The returned reference is the guarded one, so pooling over sessions scores the same samples."""

    from respi_net.phase_metrics import guard_boundaries, score_phases

    y, p = session_labels(y_full, p, fs)
    n = len(y)
    yg = guard_boundaries(y, fs)
    keep = yg != IGNORE
    s = score_phases(yg[keep], p[keep])
    res = {"frames": int(keep.sum()), "accuracy": s.accuracy, "macro_f1": s.macro_f1,
           "f1": {k: v["f1"] for k, v in s.per_class.items() if v["support"]},
           "f1_hold": s.per_class.get("hold", {}).get("f1") if np.any(yg == HOLD) else None,
           **hold_events(y, p, fs), "transitions": transition_delays(y, p, np.arange(n) / fs, fs)}
    return res, yg, p


def pooled(rows: list[tuple[np.ndarray, np.ndarray]], fs: float, per: list[dict]) -> dict:
    from respi_net.phase_metrics import score_phases

    y = np.concatenate([a[a != IGNORE] for a, _ in rows])
    p = np.concatenate([b[a != IGNORE] for a, b in rows])
    s = score_phases(y, p)
    frame = [x for r in per for x in r["transitions"]["_frame"]]
    shown = [x for r in per for x in r["transitions"]["_shown"]]
    return {"frames": int(len(y)), "accuracy": s.accuracy, "macro_f1": s.macro_f1,
            "f1": {k: v["f1"] for k, v in s.per_class.items() if v["support"]},
            "f1_hold": s.per_class.get("hold", {}).get("f1"),
            "reference_holds": sum(r["reference_holds"] for r in per), "found": sum(r["found"] for r in per),
            "false_holds": sum(r["false_holds"] for r in per),
            "transitions": {"reference_changes": sum(r["transitions"]["reference_changes"] for r in per),
                            "matched": len(frame), "median_frame_s": float(np.median(frame)) if frame else None,
                            "median_abs_frame_s": float(np.median(np.abs(frame))) if frame else None,
                            "median_shown_s": float(np.median(shown)) if shown else None}}


def strip(d):
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if not k.startswith("_")}
    return d


def cmd_compare(args) -> int:
    import torch
    from respi_net.phase_model import load_checkpoint

    torch.set_num_threads(args.threads)
    candidate = Path(args.candidate)
    models = {"current": CURRENT, "candidate": candidate}
    dec = {k: load_checkpoint(v)[1]["decoding"] for k, v in models.items()}
    assert dec["current"] == dec["candidate"], dec
    splits = a121_splits()
    result = {"models": {k: str(v.relative_to(ROOT)) for k, v in models.items()}, "decoding": dec["current"],
              "warmup_s": WARMUP_S, "wait_frames": WAIT_FRAMES, "chunk_frames": CHUNK, "a121": {}, "external": {}}
    for split in ("test", "val"):
        names = sorted(n for n, s in splits.items() if s == split)
        block = {"sessions": {}, "pooled": {}}
        collected = {k: [] for k in models}
        per = {k: [] for k in models}
        for name in names:
            run = load_run(RUNS_A121 / f"{name}.npz")
            block["sessions"][name] = {}
            for key, ckpt in models.items():
                res, y, p = score_session(run.labels, live_path(ckpt, run), run.fs)
                block["sessions"][name][key] = res
                collected[key].append((y, p))
                per[key].append(res)
            log(f"{split} {name}: " + "  ".join(f"{k} acc {block['sessions'][name][k]['accuracy']:.3f} F1h {block['sessions'][name][k]['f1_hold']}" for k in models))
        for key in models:
            block["pooled"][key] = pooled(collected[key], FS, per[key])
            belt = [i for i, n in enumerate(names) if n.startswith("a121_belt_")]
            if belt and len(belt) < len(names):
                block[f"pooled_belt_only_{key}"] = pooled([collected[key][i] for i in belt], FS, [per[key][i] for i in belt])
        result["a121"][split] = block
    # external test people: same live decoder over each whole run
    ext = external_runs_by_split()
    for dataset in sorted({r.meta.get("dataset") for r in ext["test"]}):
        runs = [r for r in ext["test"] if r.meta.get("dataset") == dataset]
        block = {"runs": len(runs), "people": len({r.subject for r in runs})}
        for key, ckpt in models.items():
            rows, per = [], []
            for run in runs:
                res, y, p = score_session(run.labels, live_path(ckpt, run), FS)
                rows.append((y, p))
                per.append(res)
            block[key] = pooled(rows, FS, per)
        result["external"][dataset] = block
        log(f"external {dataset}: " + "  ".join(f"{k} acc {block[k]['accuracy']:.3f} mF1 {block[k]['macro_f1']:.3f} holds {block[k]['found']}/{block[k]['reference_holds']}" for k in models))
    (OUT / "compare.json").write_text(json.dumps(strip(result), indent=1, default=float))
    log(f"wrote {OUT / 'compare.json'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    sub.add_parser("a121")
    for name in ("stage1", "stage2"):
        p = sub.add_parser(name)
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--epochs", type=int, default=20)
    p = sub.add_parser("compare")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--candidate", default=str(OUT / "stage2_a121" / "model.pt"))
    args = ap.parse_args(argv)
    return {"prepare": cmd_prepare, "a121": cmd_a121, "stage1": cmd_stage1, "stage2": cmd_stage2, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
