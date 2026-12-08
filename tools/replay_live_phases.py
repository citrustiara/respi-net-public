#!/usr/bin/env python
"""Replay recorded A121 sessions through the app's live path and score the phases it shows.

Two checks per labelled belt session:

1. ``exact`` -- the labelled run's own features (zero-phase filtered, as in the
   datasets) pushed through :class:`respi_net.live_phases.LivePhaseNetwork` a few
   frames at a time must give the same phases as the offline pipeline
   (``nn_dataset.causal_normalise`` over the whole run, one forward pass, the live
   smoother).  This proves the live preprocessing equals the training one.
2. ``app`` -- the raw ``a121.csv`` rows fed, in GUI-sized chunks, through
   :class:`A121LiveTraceProcessor` (causal filter, live range selection, Acconeer's
   recorded target as the app uses it) and then the live network: what the app
   would have drawn.  Scored against the belt labels frame by frame (frames match
   1:1), after a 20 s warm-up, against the offline result on the same frames.

Inference only, one thread.

    .venv/bin/python tools/replay_live_phases.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch

from respi_net.a121 import A121_CAPTURE_COLUMNS
from respi_net.a121_vitals import A121LiveTraceProcessor
from respi_net.breath_phases import HOLD, IGNORE
from respi_net.live_phases import LivePhaseNetwork

DEFAULT_PHASE_MODEL = ROOT / "runs" / "breath_phase" / "compare_v1" / "pretrain_tcn_s0" / "model.pt"
from respi_net.nn_dataset import causal_normalise, load_run
from respi_net.phase_metrics import guard_boundaries, score_phases
from respi_net.phase_model import OnlinePhaseSmoother, load_checkpoint

RUNS = ROOT / "data" / "processed" / "breath_phases" / "a121_belt" / "runs"
RAW = ROOT / "data" / "raw" / "nn" / "a121_belt"
SESSIONS = {  # labelled run -> split it belongs to in dataset_finetune_v1
    "sitting_side_80cm_free_2001-03-10": "test",
    "sitting_140cm_new_lens_2001-08-07": "test",
    "sitting_side_50cm_free_2001-10-05": "val",
}
WARMUP_S = 20.0
CHUNK = 5  # frames per GUI tick (0.25 s at 20 Hz)
OUT = ROOT / "runs" / "breath_phase" / "live_replay" / "summary.json"


def offline_phases(features: np.ndarray, fs: float, checkpoint: Path) -> np.ndarray:
    model, info = load_checkpoint(checkpoint)
    x = torch.as_tensor(causal_normalise(features, fs))[None]
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].T.numpy()
    smoother = OnlinePhaseSmoother(fs, **{k: info["decoding"][k] for k in ("min_phase_s", "confirm_frames", "threshold")})
    return np.fromiter((smoother.step(p) for p in probs), dtype=int, count=len(probs))


def chunked(network: LivePhaseNetwork, time_s: np.ndarray, chest: np.ndarray, echo: np.ndarray) -> np.ndarray:
    network.reset()
    out = [network.push(time_s[i : i + CHUNK], chest[i : i + CHUNK], echo[i : i + CHUNK])[1] for i in range(0, len(chest), CHUNK)]
    return np.concatenate(out)


def app_replay(csv: Path, network: LivePhaseNetwork) -> tuple[np.ndarray, dict]:
    df = pd.read_csv(csv)
    rows = df.reindex(columns=A121_CAPTURE_COLUMNS).astype(object).where(df.reindex(columns=A121_CAPTURE_COLUMNS).notna(), None).values.tolist()
    targets = pd.to_numeric(df.get("AcconeerTargetDistance_m"), errors="coerce").to_numpy(dtype=float) if "AcconeerTargetDistance_m" in df else np.full(len(df), np.nan)
    processor = A121LiveTraceProcessor()
    network.reset()
    seen, phases = 0, []
    for i in range(0, len(rows), CHUNK):
        target = targets[min(i + CHUNK, len(rows)) - 1]
        result = processor.process_rows(rows[i : i + CHUNK], target_distance_m=float(target) if np.isfinite(target) and target > 0 else None,
                                        use_gating=bool(np.isfinite(target) and target > 0))
        new = processor.processed_count - seen
        seen = processor.processed_count
        if result is None or new <= 0:
            continue
        phases.append(network.push(result.times_s[-new:], result.chest_mm[-new:], result.echo_db[-new:])[1])
    return np.concatenate(phases), {"fs": processor.fs, "frames_processed": seen, "range_m": processor.target_distance_m}


def score(labels: np.ndarray, predicted: np.ndarray, fs: float) -> dict:
    n = min(len(labels), len(predicted))
    y, p = labels[:n].copy(), predicted[:n]
    y[: int(WARMUP_S * fs)] = IGNORE
    held = y == HOLD
    holds = int(np.count_nonzero(held & np.diff(held, prepend=False)))
    y = guard_boundaries(y, fs)  # default tolerance around reference changes (phase_metrics.GUARD_*)
    keep = (y != IGNORE) & (p != IGNORE)
    s = score_phases(y[keep], p[keep])
    return {"frames": int(keep.sum()), "accuracy": round(s.accuracy, 4), "macro_f1": round(s.macro_f1, 4),
            "f1_hold": round(s.per_class.get("hold", {}).get("f1", float("nan")), 3), "holds": holds}


def main() -> None:
    torch.set_num_threads(1)
    network = LivePhaseNetwork(DEFAULT_PHASE_MODEL)
    summary: dict = {"model": str(DEFAULT_PHASE_MODEL.relative_to(ROOT)), "warmup_s": WARMUP_S, "chunk_frames": CHUNK, "sessions": {}}
    for session, split in SESSIONS.items():
        run = load_run(RUNS / f"a121_belt_{session}.npz")
        chest, echo = run.features[0], run.features[2]
        offline = offline_phases(run.features, run.fs, DEFAULT_PHASE_MODEL)
        live_same_input = chunked(network, run.time_s, chest, echo)
        n = len(live_same_input)  # the last frame waits for a successor
        agree = float(np.mean(offline[:n] == live_same_input))
        app, info = app_replay(RAW / session / "a121.csv", network)
        summary["sessions"][session] = {
            "split": split,
            "exact_agreement": round(agree, 5),
            "offline_pipeline": score(run.labels, offline, run.fs),
            "app_live_path": score(run.labels, app, run.fs),
            "app_vs_offline_agreement": round(float(np.mean(app[: min(len(app), n)] == offline[: min(len(app), n)])), 4),
            **info,
        }
        print(session, json.dumps(summary["sessions"][session]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=1))
    print(OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
