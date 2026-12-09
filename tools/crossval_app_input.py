#!/usr/bin/env python
"""Live comparison of the cross-validation with the app's input for both methods.

The cross-validation (``tools/crossval_breath_phase_training.py``) scored the held-out sessions on the dataset
signal, low-passed at 2 Hz in both directions over the whole run.  Live, the app low-passes a window that ends 0.1 s
after each frame (``replay_phase_filter.buffered``).  Here the held-out windows are rebuilt from the raw radar of each
session with that filter (same range, same echo, same windows and labels), and both the network (the online smoother
of the app) and the real-time rules see exactly that input.  ``--input dataset`` rebuilds the windows from the
dataset signal instead and must reproduce the stored cross-validation result.

    uv run --extra ml python tools/crossval_app_input.py --input dataset
    uv run --extra ml python tools/crossval_app_input.py --input app
    uv run --extra ml python tools/crossval_app_input.py --input app --convention   # the lag correction on that input
    uv run --extra ml python tools/crossval_app_input.py --input app --net-delay 1  # network scored one frame later

``--net-delay N`` scores the network's live path N frames later.  Its velocity input is a central difference, so live
the decision for a frame exists only once the next frame has arrived.  The live rules now use the same central
difference (since 2026-12-07), so both methods wait one frame and no delay is needed for a fair comparison; the option
is kept for the check that was made before that change.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np

import crossval_breath_phase_training as cv
from replay_live_phases import RAW, RUNS
from replay_phase_filter import buffered
from respi_net.chest_signal import a121_chest_signal
from respi_net.nn_dataset import load_run, make_windows
from train_breath_phase_model import load_windows

OUT_DIR = ROOT / "runs" / "breath_phase" / "crossval_app_input"


def rebuilt(fold: str, source: str):
    data = load_windows(cv.setup_for(fold).finetune)
    index = cv.held_out(data, fold)
    session = cv.FOLDS[fold][0]
    run = load_run(RUNS / f"a121_belt_{session}.npz")
    if source == "app":
        signal = a121_chest_signal(RAW / session / "a121.csv")
        np.testing.assert_array_equal(signal.time_s, run.time_s, err_msg=f"Radar and label time grids differ: {session}")
        chest = buffered(signal.raw, run.fs)
        features = np.vstack((chest, np.gradient(chest) * run.fs, signal.echo_db)).astype(np.float32)
        run = dataclasses.replace(run, features=features)
    meta = data.meta
    windows = make_windows([run], window_s=meta["window_s"], stride_s=meta["stride_s"], warmup_s=meta["warmup_s"])
    np.testing.assert_array_equal(windows["y"], data.y[index], err_msg=f"labels differ: {fold}")
    np.testing.assert_allclose(windows["start_s"], data.start_s[index], err_msg=f"window starts differ: {fold}")
    if source == "dataset":
        np.testing.assert_allclose(windows["X"], data.X[index], atol=1e-4, err_msg=f"rebuilt windows differ: {fold}")
    data.X[index] = windows["X"]
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", choices=("dataset", "app"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--net-delay", type=int, default=0, help="score the network's live path this many frames later")
    parser.add_argument("--convention", action="store_true", help="run tools/phase_convention_shift.py's cross-validation part")
    args = parser.parse_args()
    cache = {fold: rebuilt(fold, args.input) for fold in cv.FOLDS}
    lookup = lambda path: next(d for f, d in cache.items() if Path(cv.setup_for(f).finetune) == Path(path))
    cv.load_windows = lookup
    if args.net_delay:
        original = cv.model_paths

        def delayed(folder, data, index):
            paths = original(folder, data, index)
            online = paths["online"].copy()
            online[:, args.net_delay:] = paths["online"][:, :-args.net_delay]
            online[:, :args.net_delay] = paths["online"][:, :1]  # a window's first frames repeat its first decision
            return {**paths, "online": online}

        cv.model_paths = delayed
    if args.convention:  # held-out windows on the chosen input; lags still chosen on the unchanged validation windows
        import torch
        import phase_convention_shift as pcs
        import train_breath_phase_model as tbm

        torch.set_num_threads(1)
        tbm.load_windows = lookup
        pcs.LAG_MAX_S, pcs.BASE_GUARD = 2.0, True
        out = OUT_DIR / f"convention_{args.input}{f'_delay{args.net_delay}' if args.net_delay else ''}"
        result = pcs.run(list(cv.FOLDS), args.seeds, out, False)
        print(pcs.markdown(result))
        return 0
    summary = cv.summarise(list(cv.FOLDS), args.seeds, ["pretrain"], "tcn")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"summary_{args.input}{f'_delay{args.net_delay}' if args.net_delay else ''}.json"
    out.write_text(json.dumps(cv._jsonable(summary), indent=1) + "\n")
    for name in ("pretrain", "detector"):
        row = summary["overall"][name]["online"]
        print(f"{name:9s} live: acc {100 * row['accuracy']:.1f}  macro-F1 {row['macro_f1']:.3f}  F1 hold {row['f1_hold']:.2f}  "
              f"error {row['boundary_error_s']:.2f} s  false/min {row['false_per_min']:.1f}  holds {row['holds_found_per_seed']} of {row['holds']}")
        print("   per session:", {fold: round(100 * summary["per_fold"][fold][name]["online"]["accuracy"], 1) for fold in cv.FOLDS})
    print(out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
