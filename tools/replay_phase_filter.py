#!/usr/bin/env python
"""Compare the live and bidirectional filters on the same fixed-range chest signal.

Use the app's checkpoint and online smoother for both filters. Also score the
one-sided result moved two samples earlier, as a fixed correction after recording.

    uv run --extra ml python tools/replay_phase_filter.py
"""

from __future__ import annotations

import json

import numpy as np
import torch

from replay_live_phases import DEFAULT_PHASE_MODEL, OUT, RAW, ROOT, RUNS, SESSIONS, offline_phases, score
from respi_net.chest_signal import a121_chest_signal, light_filter
from respi_net.nn_dataset import load_run

SHIFT_FRAMES = 2


def main() -> None:
    torch.set_num_threads(1)
    summary = {"model": str(DEFAULT_PHASE_MODEL.relative_to(ROOT)), "shift_frames": SHIFT_FRAMES, "sessions": {}}
    for session, split in SESSIONS.items():
        run = load_run(RUNS / f"a121_belt_{session}.npz")
        signal = a121_chest_signal(RAW / session / "a121.csv")
        np.testing.assert_array_equal(signal.time_s, run.time_s, err_msg=f"Radar and label time grids differ: {session}")

        paths = {}
        for name, chest in (
            ("bidirectional", signal.chest),
            ("causal", light_filter(signal.raw, run.fs, causal=True)),
        ):
            features = np.vstack((chest, np.gradient(chest) * run.fs, signal.echo_db)).astype(np.float32)
            paths[name] = offline_phases(features, run.fs, DEFAULT_PHASE_MODEL)

        # Keep the same reference frames for both filters and for the corrected predictions.
        labels = run.labels[:-SHIFT_FRAMES]
        result = {
            "split": split,
            "shift_s": SHIFT_FRAMES / run.fs,
            "bidirectional": score(labels, paths["bidirectional"][:-SHIFT_FRAMES], run.fs),
            "causal": score(labels, paths["causal"][:-SHIFT_FRAMES], run.fs),
            "causal_shifted": score(labels, paths["causal"][SHIFT_FRAMES:], run.fs),
        }
        summary["sessions"][session] = result
        print(session, json.dumps(result))

    output = OUT.with_name("filter_only.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=1) + "\n")
    print(output.relative_to(ROOT))


if __name__ == "__main__":
    main()
