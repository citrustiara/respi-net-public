#!/usr/bin/env python
"""How far the label convention of the A121 belt sessions is from hand labels.

The A121 belt labels come from ``detect_phases(belt, fs, min_hold_s=2.0)`` (offline), holds merged.  Here exactly that
call runs on the strain-belt recordings of Szymański et al. 2025, whose phases were marked by hand (published labels,
corrected 0.2 s for their known lead, two holds merged into one), on the project's 20 Hz grid.  Noise samples of the hand
labels are left out.  Also shown: the same against hand labels with holds shorter than 2 s folded into the breaths
around them (the detector cannot call a hold shorter than its minimum).

    .venv/bin/python tools/phase_detector_vs_manual.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from respi_net.breath_phases import IGNORE, NOISE, fold_short_holds, merge_holds
from respi_net.phase_baseline import detect_phases
from respi_net.phase_metrics import boundary_errors, score_phases
from respi_net.szymanski_dataset import recordings, to_labelled_run

OUT = ROOT / "runs" / "breath_phase" / "target_v1" / "detector_vs_manual.json"


def main() -> int:
    runs = [to_labelled_run(r) for r in recordings() if r.sensor == "tensometer"]
    result = {}
    for name, fold in (("hand_labels", None), ("hand_labels_holds_from_2s", 2.0)):
        ys, ps, errs, det, n_ref = [], [], [], [], 0
        for run in runs:
            pred = merge_holds(detect_phases(run.features[0], run.fs, min_hold_s=2.0))
            ref = np.where(run.labels == NOISE, IGNORE, run.labels)
            if fold is not None:
                ref = fold_short_holds(ref, run.fs, fold)
            ys.append(ref); ps.append(pred)
            t = boundary_errors(ref, pred, run.time_s)
            det.append((t.detection_rate, t.reference_boundaries if hasattr(t, "reference_boundaries") else 0))
            errs.append((t.median_abs_error_s, t.median_delay_s))
        y, p = np.concatenate(ys), np.concatenate(ps)
        s = score_phases(y, p)
        result[name] = {"recordings": len(runs), "minutes": round(sum(len(r.labels) for r in runs) / 20 / 60, 1),
                        "accuracy": s.accuracy, "macro_f1": s.macro_f1,
                        "f1": {k: v["f1"] for k, v in s.per_class.items() if v["support"]},
                        "boundary_median_abs_error_s_median_over_recordings": float(np.nanmedian([e[0] for e in errs])),
                        "boundary_median_signed_s_median_over_recordings": float(np.nanmedian([e[1] for e in errs])),
                        "boundary_detection_median_over_recordings": float(np.nanmedian([d[0] for d in det]))}
        print(name, json.dumps(result[name]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
