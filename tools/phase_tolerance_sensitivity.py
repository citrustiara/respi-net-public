#!/usr/bin/env python
"""How much of the phase-labelling error is a constant boundary offset (a labelling convention) and how much is
real misrecognition?

The research scores phases sample by sample with no slack at the boundaries.  This sensitivity analysis re-scores the
same predictions three more ways:

* ``guard``: reference samples within 0.25 s / 0.5 s of a class change are left out (where an inhale ends is fuzzy
  by a few tenths of a second in any reference);
* ``lag``: the prediction is shifted by one constant lag per method and data set (searched over +-1 s, the lag that
  maximises accuracy -- an optimistic upper bound, reported next to the lag it needed);
* ``lag+guard``: both.

Sets: the leave-one-session-out cross-validation on the study participant's radar + belt sessions (the chosen pretrain +
fine-tune TCN, 3 seeds, and the rule-based detector; live and whole-window decoding) and the external Schellenberger
/ Shi / VITALSENSE-120 recordings (network with Viterbi, detector offline and causal) exactly as
``tools/breath_external_test.py`` and ``tools/breath_external_vitalsense.py`` prepare them.  Nothing is trained or
tuned; the strict column reproduces the research numbers.

    uv run --extra ml python tools/phase_tolerance_sensitivity.py
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import torch

from respi_net.breath_phases import HOLD, IGNORE
from respi_net.phase_metrics import score_phases

OUT = ROOT / "runs" / "breath_phase" / "tolerance_v1"
LAG_MAX_S = 1.0


def guard(y: np.ndarray, reach: int) -> np.ndarray:
    """``y`` with ``reach`` samples on each side of every class change set to IGNORE."""

    out = y.copy()
    if reach <= 0:
        return out
    labelled = y != IGNORE
    change = np.flatnonzero((np.diff(y) != 0) & labelled[1:] & labelled[:-1]) + 1
    for k in change:
        out[max(0, k - reach): k + reach] = IGNORE
    return out


def shift(p: np.ndarray, lag: int) -> np.ndarray:
    """Prediction moved earlier by ``lag`` samples (positive = the method was late); vacated samples IGNORE."""

    if lag == 0:
        return p
    out = np.full_like(p, IGNORE)
    if lag > 0:
        out[:-lag] = p[lag:]
    else:
        out[-lag:] = p[:lag]
    return out


def accuracy(ys: list[np.ndarray], ps: list[np.ndarray], reach: int = 0, lag: int = 0) -> tuple[float, float]:
    y = np.concatenate([guard(a, reach) for a in ys])
    p = np.concatenate([shift(b, lag) for b in ps])
    keep = (y != IGNORE) & (p != IGNORE)
    s = score_phases(np.where(keep, y, IGNORE), np.where(keep, p, IGNORE))
    return float(s.accuracy), float(s.per_class["hold"]["f1"]) if s.per_class["hold"]["support"] else math.nan


def sensitivity(ys: list[np.ndarray], ps: list[np.ndarray], fs: float) -> dict[str, Any]:
    lags = range(-int(LAG_MAX_S * fs), int(LAG_MAX_S * fs) + 1)
    by_lag = {lag: accuracy(ys, ps, lag=lag)[0] for lag in lags}
    best = max(by_lag, key=by_lag.get)
    out: dict[str, Any] = {"strict": accuracy(ys, ps)[0], "hold_f1": accuracy(ys, ps)[1]}
    for g in (0.25, 0.5):
        out[f"guard_{g}"] = accuracy(ys, ps, reach=int(round(g * fs)))[0]
    out["lag_s"] = best / fs
    out["lag"] = by_lag[best]
    out["lag_guard_0.25"] = accuracy(ys, ps, reach=int(round(0.25 * fs)), lag=best)[0]
    out["lag_hold_f1"] = accuracy(ys, ps, lag=best)[1]
    return out


# ---------------------------------------------------------------- cross-validation (participant's sessions)


def crossval() -> dict[str, Any]:
    from crossval_breath_phase_training import FOLDS, detector_paths, held_out, model_paths, setup_for
    from compare_breath_phase_training import run_dir
    from train_breath_phase_model import load_windows

    parts: dict[str, dict[str, list]] = {}  # method -> {"y": [...], "p": [...]}
    fs = 20.0
    for fold in FOLDS:
        setup = setup_for(fold)
        data = load_windows(setup.finetune)
        fs = float(data.fs)
        index = held_out(data, fold)
        y = data.y[index].astype(int)
        det = detector_paths(data, index)
        for decoding in ("online", "viterbi"):
            name = f"detector_{decoding}"
            parts.setdefault(name, {"y": [], "p": []})
            parts[name]["y"] += list(y); parts[name]["p"] += list(det[decoding].astype(int))
        for seed in (0, 1, 2):
            folder = run_dir("pretrain", "tcn", seed, setup)
            if not (folder / "model.pt").exists():
                continue
            paths = model_paths(folder, data, index)
            for decoding in ("online", "viterbi"):
                name = f"network_{decoding}"
                parts.setdefault(name, {"y": [], "p": []})
                parts[name]["y"] += list(y); parts[name]["p"] += list(paths[decoding].astype(int))
        print(f"cv fold {fold} done", flush=True)
    return {name: sensitivity(v["y"], v["p"], fs) for name, v in parts.items()}


# ---------------------------------------------------------------- external sets


def external() -> dict[str, Any]:
    import breath_external_test as bet
    import breath_external_vitalsense as bev
    from breath_phases_at_night import MODELS
    from respi_net.chest_signal import light_filter
    from respi_net.phase_baseline import detect_phases
    from respi_net.phase_metrics import transition_log_matrix
    from respi_net.phase_model import load_checkpoint

    loaded = [load_checkpoint(p) for p in MODELS]
    models = [m for m, _ in loaded]
    transitions = transition_log_matrix(math.log(loaded[0][1]["decoding"]["switch_prob"]))
    recs = bet.recordings()
    for r in bev.recordings():
        r["dataset"] = "vitalsense"
        recs.append(r)
    for r in recs:  # identical to breath_external_test.main
        ref = light_filter(r["reference"] if r["reference_up_is_inhale"] else -r["reference"], bet.FS)
        chest = light_filter(r["radar"], bet.FS)
        pol = bet.radar_polarity(chest)
        chest = chest * (pol if pol != 0 else 1)
        ref = np.roll(ref, -bet.lag_samples(chest, ref))
        r["chest"], r["labels"] = chest, detect_phases(ref, bet.FS)
        r["det_offline"], r["det_causal"] = detect_phases(chest, bet.FS), detect_phases(chest, bet.FS, causal=True)
    for r, p in zip(recs, bet.network_paths([r["chest"] for r in recs], models, transitions)):
        r["net"] = p
    skip = int(bet.SKIP_S * bet.FS)
    out: dict[str, Any] = {}
    for dataset in ("schellenberger", "shi", "vitalsense"):
        group = [r for r in recs if r["dataset"] == dataset]
        out[dataset] = {"recordings": len(group)}
        for name, key in (("network_viterbi", "net"), ("detector_offline", "det_offline"), ("detector_causal", "det_causal")):
            ys = [np.asarray(r["labels"][skip:], int) for r in group]
            ps = [np.asarray(r[key][skip:], int) for r in group]
            out[dataset][name] = sensitivity(ys, ps, bet.FS)
        print(f"external {dataset} done", flush=True)
    return out


def markdown(result: dict[str, Any]) -> str:
    head = ("| set | method | strict % | guard 0.25 s | guard 0.5 s | best lag s | lag-corrected % | lag + guard 0.25 | "
            "hold F1 strict / lag |\n|---|---|---|---|---|---|---|---|---|")
    lines = [head]
    rows = [("CV (author)", k, v) for k, v in result["crossval"].items()]
    rows += [(d, k, v) for d, block in result["external"].items() for k, v in block.items() if isinstance(v, dict)]
    for name, method, r in rows:
        lines.append(f"| {name} | {method} | {100 * r['strict']:.1f} | {100 * r['guard_0.25']:.1f} | {100 * r['guard_0.5']:.1f} | "
                     f"{r['lag_s']:+.2f} | {100 * r['lag']:.1f} | {100 * r['lag_guard_0.25']:.1f} | "
                     f"{r['hold_f1']:.2f} / {r['lag_hold_f1']:.2f} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    torch.set_num_threads(2)
    result = {"crossval": crossval(), "external": external()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (OUT / "summary.md").write_text(markdown(result), encoding="utf-8")
    print(markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
