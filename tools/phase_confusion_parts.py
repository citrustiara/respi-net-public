#!/usr/bin/env python
"""Confusion matrices of the chosen breathing-phase network on the two parts of the test split.

The test split mixes the coach runs (guided breathing, labels from the coach cues snapped to the radar's turning
points, so not independent of the radar) and the belt sessions (free breathing, labels from the strain belt).
This runs the saved models of ``runs/breath_phase/compare_v1/pretrain_tcn_s{0,1,2}`` once more -- inference only,
on the CPU with one thread -- with the live smoother (as the coach/belt table of ``summary_holds.md``) and writes the
matrices summed over the seeds, plus the realtime detector's, to
``runs/breath_phase/compare_v1/confusion_parts.json``.

    .venv/bin/python tools/phase_confusion_parts.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np
import torch

from respi_net.breath_phases import CLASS_NAMES
from respi_net.phase_baseline import detect_phases
from respi_net.phase_metrics import confusion_matrix, guard_boundaries, score_phases
from respi_net.phase_model import load_checkpoint
from compare_breath_phase_training import FINETUNE, OUT_DIR
from train_breath_phase_model import SMOOTHER_KEYS, forward_split, load_windows, online_windows, select_channels

OUT = OUT_DIR / "confusion_parts.json"


def parts(data, index: np.ndarray) -> dict[str, np.ndarray]:
    belt = np.char.startswith(data.run_id[index].astype(str), "a121_belt")
    return {"coach": ~belt, "belt": belt}


def summarise(y: np.ndarray, path: np.ndarray) -> dict:
    y = guard_boundaries(y, 20.0)  # default tolerance around reference changes (phase_metrics.GUARD_*)
    scores = score_phases(y.ravel(), path.ravel())
    return {"confusion": confusion_matrix(y.ravel(), path.ravel()).tolist(), "accuracy": scores.accuracy,
            "f1_hold": scores.per_class["hold"]["f1"]}


def main() -> None:
    torch.set_num_threads(1)
    data = load_windows(FINETUNE)
    index = data.indices("test")
    y = data.y[index]
    masks = parts(data, index)
    result: dict = {"classes": list(CLASS_NAMES), "rows": "reference", "columns": "prediction",
                    "mode": "live smoother (network) / realtime detector", "windows": {k: int(m.sum()) for k, m in masks.items()},
                    "network": {}, "network_per_seed": {}, "detector": {}}

    totals = {name: np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64) for name in masks}
    for seed in range(3):
        model, info = load_checkpoint(OUT_DIR / f"pretrain_tcn_s{seed}" / "model.pt")
        X = select_channels(data, info["channels"])[index]
        log_probs, _ = forward_split(model, X, torch.device("cpu"))
        path = online_windows(log_probs, data.fs, {key: info["decoding"][key] for key in SMOOTHER_KEYS})
        result["network_per_seed"][seed] = {name: summarise(y[m], path[m]) for name, m in masks.items()}
        for name, m in masks.items():
            totals[name] += np.array(result["network_per_seed"][seed][name]["confusion"])
    for name, matrix in totals.items():
        per_seed = [result["network_per_seed"][s][name] for s in range(3)]
        result["network"][name] = {"confusion": matrix.tolist(),
                                   "accuracy": float(np.mean([p["accuracy"] for p in per_seed])),
                                   "f1_hold": float(np.mean([p["f1_hold"] for p in per_seed]))}

    chest = data.X[index, data.channels.index("chest")]
    detected = np.stack([detect_phases(window.astype(float), data.fs, causal=True) for window in chest])
    result["detector"] = {name: summarise(y[m], detected[m]) for name, m in masks.items()}

    OUT.write_text(json.dumps(result, indent=1))
    for name in masks:
        print(f"{name}: windows {result['windows'][name]}, network accuracy {result['network'][name]['accuracy']:.3f} "
              f"F1 hold {result['network'][name]['f1_hold']:.2f}; detector {result['detector'][name]['accuracy']:.3f}")
    print(OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
