#!/usr/bin/env python
"""External sets, both methods live on the app's input: the network with the app's online smoother vs the real-time rules.

``tools/breath_external_test.py`` and ``tools/breath_external_vitalsense.py`` scored the network with the Viterbi
decoder over whole recordings next to the rules offline and causal.  Here both methods work as in the app: the radar
trace is low-passed at 2 Hz over a window that ends 0.1 s after each sample (``replay_phase_filter.buffered``), the
network (fixed-split variant A, three seeds averaged) is decoded by the online smoother with its saved settings, and the
rules run causally on the same trace.  Recordings, labels (offline rules on the reference), radar polarity and the
radar-reference lag are exactly as in those scripts.

    uv run --extra ml python tools/breath_external_live.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np
import torch

import breath_external_test as ext
import breath_external_vitalsense as vs
from replay_phase_filter import buffered
from respi_net.chest_signal import light_filter
from respi_net.nn_dataset import causal_normalise
from respi_net.phase_baseline import detect_phases
from respi_net.phase_model import load_checkpoint
from train_breath_phase_model import SMOOTHER_KEYS, online_windows

FS = ext.FS
OUT = ROOT / "runs" / "breath_external_live"


def prepare(r: dict) -> None:
    ref = light_filter(r["reference"] if r["reference_up_is_inhale"] else -r["reference"], FS)
    chest = light_filter(r["radar"], FS)
    pol = ext.radar_polarity(chest)
    sign = pol if pol != 0 else 1
    lag = ext.lag_samples(chest * sign, ref)
    r["labels"] = ext.detect_phases(np.roll(ref, -lag), FS)
    r["app"] = buffered(np.asarray(r["radar"], float), FS) * sign


def main() -> int:
    torch.set_num_threads(4)
    loaded = [load_checkpoint(p) for p in ext.MODELS]
    models = [m.eval() for m, _ in loaded]
    smoother = {key: loaded[0][1]["decoding"][key] for key in SMOOTHER_KEYS}
    recs = ext.recordings() + vs.recordings()
    print(f"{len(recs)} recordings", flush=True)
    for r in recs:
        prepare(r)
        feats = np.vstack([r["app"], np.gradient(r["app"]) * FS, np.zeros_like(r["app"])])
        x = torch.from_numpy(causal_normalise(feats, FS).astype(np.float32))[None]
        with torch.no_grad():
            stacked = torch.stack([torch.log_softmax(m(x), dim=1) for m in models])
            lp = (torch.logsumexp(stacked, dim=0) - math.log(len(models))).numpy()
        r["net_live"] = online_windows(lp, FS, smoother)[0]
        r["rules_live"] = detect_phases(r["app"], FS, causal=True)
    result = {}
    for dataset in ("schellenberger", "shi", "vitalsense"):
        group = [r for r in recs if r["dataset"] == dataset]
        scenarios = {"all": group, **{sc: [r for r in group if r["scenario"] == sc] for sc in sorted({r["scenario"] for r in group})}}
        result[dataset] = {"recordings": len(group), "people": len({r["person"] for r in group}), "scenarios": {
            sc: {name: ext.score([r["labels"] for r in sub], [r[key] for r in sub]) for name, key in
                 (("network_live", "net_live"), ("detector_causal", "rules_live"))}
            for sc, sub in scenarios.items() if len(sub) >= 2}}
        for name in ("network_live", "detector_causal"):
            row = result[dataset]["scenarios"]["all"][name]
            print(f"{dataset:15s} {name:16s} acc {100 * row['accuracy']:.1f}  macro-F1 {row['macro_f1']:.3f}  "
                  f"F1 hold {row['f1'].get('hold', float('nan')):.2f}  false/min {row['false_per_min']:.1f}  "
                  f"holds >= 5 s {row['holds_found']} of {row['holds']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    print((OUT / "summary.json").relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
