#!/usr/bin/env python
"""Compare the app's low-pass with the bidirectional one on the same fixed-range chest signal.

The app filters a window that ends CHEST_LOOKAHEAD_FRAMES (0.1 s) after each frame, zero-phase
(``buffered``); the datasets filtered the whole run (``bidirectional``).  The old one-sided filter
(``causal``) is kept for reference.  Same checkpoint and online smoother for all three.

    uv run --extra ml python tools/replay_phase_filter.py
"""

from __future__ import annotations

import json

import numpy as np
import torch

from replay_live_phases import DEFAULT_PHASE_MODEL, OUT, RAW, ROOT, RUNS, SESSIONS, offline_phases, score
from respi_net.a121_vitals import CHEST_HISTORY_FRAMES, CHEST_LOOKAHEAD_FRAMES
from respi_net.chest_signal import a121_chest_signal, light_filter
from scipy.signal import butter, sosfiltfilt
from respi_net.nn_dataset import load_run

SHIFT_FRAMES = 2  # frames dropped at the end so every filter is scored on the same frames


def buffered(x: np.ndarray, fs: float) -> np.ndarray:
    sos = butter(2, 2.0, btype="lowpass", fs=fs, output="sos")
    out = np.empty(len(x))
    for i in range(len(x)):
        lo = max(0, i - CHEST_HISTORY_FRAMES)
        w = x[lo : min(len(x), i + CHEST_LOOKAHEAD_FRAMES + 1)]
        out[i] = sosfiltfilt(sos, w, padlen=min(9, len(w) - 1))[i - lo] if len(w) > 1 else w[0]
    return out


def main() -> None:
    torch.set_num_threads(1)
    summary = {"model": str(DEFAULT_PHASE_MODEL.relative_to(ROOT)), "lookahead_frames": CHEST_LOOKAHEAD_FRAMES, "sessions": {}}
    for session, split in SESSIONS.items():
        run = load_run(RUNS / f"a121_belt_{session}.npz")
        signal = a121_chest_signal(RAW / session / "a121.csv")
        np.testing.assert_array_equal(signal.time_s, run.time_s, err_msg=f"Radar and label time grids differ: {session}")

        paths = {}
        for name, chest in (
            ("bidirectional", signal.chest),
            ("buffered", buffered(signal.raw, run.fs)),
            ("causal", light_filter(signal.raw, run.fs, causal=True)),
        ):
            features = np.vstack((chest, np.gradient(chest) * run.fs, signal.echo_db)).astype(np.float32)
            paths[name] = offline_phases(features, run.fs, DEFAULT_PHASE_MODEL)

        # Keep the same reference frames for both filters and for the corrected predictions.
        labels = run.labels[:-SHIFT_FRAMES]
        result = {
            "split": split,
            "bidirectional": score(labels, paths["bidirectional"][:-SHIFT_FRAMES], run.fs),
            "buffered": score(labels, paths["buffered"][:-SHIFT_FRAMES], run.fs),
            "causal": score(labels, paths["causal"][:-SHIFT_FRAMES], run.fs),
        }
        summary["sessions"][session] = result
        print(session, json.dumps(result))

    output = OUT.with_name("filter_only.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=1) + "\n")
    print(output.relative_to(ROOT))


if __name__ == "__main__":
    main()
