#!/usr/bin/env python
"""Do the phase methods find deliberate breath holds in another radar's recordings, and how often do they invent them?

VITALSENSE-120 (Wu et al. 2026; 122.5 GHz FMCW, 24 people lying): per person a 2-minute *Apnea* recording with
deliberate breath holds of 10-20 s (two per recording, at about 40-55 s and 65-85 s) and a 2-minute *Resting*
recording without them.  The dataset has no hold markers, so reference holds are the pause runs of at least
:data:`MIN_HOLD_S` that the rule-based detector (offline) finds on the monitor's thoracic impedance -- the same
reference as the external test of the evaluation (``tools/breath_external_vitalsense.py``), prepared identically.

Methods on the radar, nothing retrained or tuned: the chosen phase network (3 seeds, Viterbi over the recording),
the rule-based detector offline and causal.  A reference hold is found when the method calls at least half of it a
pause (as in the evaluation); a predicted pause run of at least :data:`MIN_HOLD_S` is false when less than half of it
lies in a reference hold.  False pauses are counted in the Apnea recordings (outside the holds) and in the
Resting recordings (where none were asked for), per hour of scored recording.  Scoring skips the first 20 s.

Add-on: the people held out (``test``) when variants C (other radars, then A121; live decoder) and D (from C's
weights, 6 s of signal after the sample; Viterbi) were trained (``runs/breath_phase/target_v1``), scored with every
method on the same few recordings.  C and D get their own training input (2 Hz filter with a buffer of two future
samples); the radar sign comes from the breath shape for every method.

An earlier try with the night amplitude-drop detector of ``tools/apnea_feasibility.py`` was dropped: its 5-minute
baseline does not fit 2-minute recordings (events from the recording start spanning 35-55 s).

    uv run --extra ml python tools/pause_detector_vitalsense.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np
import torch

import breath_external_test as bet
from breath_external_vitalsense import recordings
from breath_phases_at_night import MODELS
from respi_net.breath_phases import HOLD
from respi_net.chest_signal import light_filter
from respi_net.phase_baseline import detect_phases
from respi_net.phase_metrics import transition_log_matrix
from respi_net.phase_model import load_checkpoint

FS = bet.FS
MIN_HOLD_S = 5.0
OUT = ROOT / "runs" / "pause_detector_vitalsense"
TARGET = ROOT / "runs" / "breath_phase" / "target_v1"
CONTEXT = ROOT / "runs" / "breath_phase" / "context_v1"
D_SHIFT = 120  # frames of signal after the sample for variant D (6 s, the shift chosen in the cross-validation)


def runs(labels: np.ndarray, min_s: float = MIN_HOLD_S) -> list[tuple[int, int]]:
    out, k = [], 0
    while k < len(labels):
        if labels[k] == HOLD:
            j = k
            while j < len(labels) and labels[j] == HOLD:
                j += 1
            if (j - k) / FS >= min_s:
                out.append((k, j))
            k = j
        else:
            k += 1
    return out


def score(y: np.ndarray, p: np.ndarray) -> dict[str, int]:
    reference, predicted = runs(y), runs(p)
    found = sum(np.mean(p[a:b] == HOLD) >= 0.5 for a, b in reference)
    in_ref = np.zeros(len(y), bool)
    for a, b in reference:
        in_ref[a:b] = True
    false = sum(np.mean(in_ref[a:b]) < 0.5 for a, b in predicted)
    return {"reference": len(reference), "found": int(found), "predicted": len(predicted), "false": int(false)}


def network_live(chests: list[np.ndarray], loaded) -> list[np.ndarray]:
    """Network A with the app's live smoother (three seeds averaged in probability)."""

    from respi_net.nn_dataset import causal_normalise
    from respi_net.phase_model import OnlinePhaseSmoother

    info = loaded[0][1]
    out = []
    with torch.no_grad():
        for chest in chests:
            feats = np.vstack([chest, np.gradient(chest) * FS, np.zeros_like(chest)])
            x = torch.from_numpy(causal_normalise(feats, FS).astype(np.float32))[None]
            probs = torch.stack([torch.softmax(m(x), dim=1)[0] for m, _ in loaded]).mean(0).T.numpy()
            smoother = OnlinePhaseSmoother(FS, **{k: info["decoding"][k] for k in ("min_phase_s", "confirm_frames", "threshold")})
            out.append(np.fromiter((smoother.step(q) for q in probs), dtype=int, count=len(probs)))
    return out


def variants_c_d(radars: list[np.ndarray], signs: list[float]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    from phase_target_tcn import buffered_filter
    from respi_net.live_phases import LivePhaseNetwork
    from respi_net.nn_dataset import causal_normalise
    from respi_net.phase_metrics import viterbi_decode

    c_net = LivePhaseNetwork(TARGET / "stage2_a121" / "model.pt")
    d_models = [load_checkpoint(CONTEXT / f"shift_6s_s{seed}" / "model.pt") for seed in (0, 1, 2)]
    d_transition = transition_log_matrix(math.log(d_models[0][1]["decoding"]["switch_prob"]))
    c_out, d_out = [], []
    for radar, sign in zip(radars, signs):
        chest = buffered_filter(sign * np.asarray(radar, float))
        t = np.arange(len(chest)) / FS
        c_net.reset()
        c_out.append(np.concatenate([c_net.push(t[i:i + 5], chest[i:i + 5], np.zeros(len(chest[i:i + 5])))[1]
                                     for i in range(0, len(chest), 5)]))
        feats = np.vstack([chest, np.gradient(chest) * FS, np.zeros_like(chest)]).astype(np.float32)
        end = len(chest) - D_SHIFT
        with torch.inference_mode():
            x = torch.from_numpy(causal_normalise(feats, FS)[None].astype(np.float32))
            lps = [torch.log_softmax(m(x)[0, :, D_SHIFT:D_SHIFT + end], dim=0).numpy().T for m, _ in d_models]
        lp = np.logaddexp.reduce(np.stack(lps), axis=0) - math.log(len(lps))
        d_out.append(viterbi_decode(lp, d_transition))
    return c_out, d_out


def summarise(recs: list[dict], methods: list[str], skip: int) -> dict:
    summary: dict = {}
    for scenario in ("Apnea", "Resting"):
        sub = [r for r in recs if r["scenario"] == scenario]
        hours = sum(len(r["labels"]) - skip for r in sub) / FS / 3600.0
        summary[scenario] = {"recordings": len(sub), "people": sorted({r["person"] for r in sub}), "scored_minutes": round(hours * 60, 1)}
        for method in methods:
            rows = []
            for r in sub:
                p = np.asarray(r[method][skip:])
                y = np.asarray(r["labels"][skip:skip + len(p)])
                rows.append(score(y, p[:len(y)]))
            total = {k: sum(x[k] for x in rows) for k in rows[0]}
            total["sensitivity"] = total["found"] / total["reference"] if total["reference"] else None
            total["false_per_hour"] = total["false"] / hours if hours else None
            summary[scenario][method] = total
    return summary


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--app-input", action="store_true",
                        help="live methods (network_live, rules_causal) on the app's 0.1 s buffered 2 Hz low-pass; writes summary_app.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    loaded = [load_checkpoint(p) for p in MODELS]
    models = [m for m, _ in loaded]
    transitions = transition_log_matrix(math.log(loaded[0][1]["decoding"]["switch_prob"]))
    recs = recordings()
    for r in recs:  # identical to breath_external_test.main
        ref = light_filter(r["reference"] if r["reference_up_is_inhale"] else -r["reference"], FS)
        chest = light_filter(r["radar"], FS)
        pol = bet.radar_polarity(chest)
        r["sign"] = float(pol if pol != 0 else 1)
        chest = chest * r["sign"]
        ref = np.roll(ref, -bet.lag_samples(chest, ref))
        r["chest"], r["labels"] = chest, detect_phases(ref, FS)
        r["live_chest"] = chest
        if args.app_input:
            from replay_phase_filter import buffered

            r["live_chest"] = buffered(np.asarray(r["radar"], float), FS) * r["sign"]
        r["rules_offline"], r["rules_causal"] = detect_phases(chest, FS), detect_phases(r["live_chest"], FS, causal=True)
    for r, p in zip(recs, bet.network_paths([r["chest"] for r in recs], models, transitions)):
        r["network"] = p
    for r, p in zip(recs, network_live([r["live_chest"] for r in recs], loaded)):
        r["network_live"] = p
    skip = int(bet.SKIP_S * FS)
    base_methods = ["network", "network_live", "rules_offline", "rules_causal"]
    summary = summarise(recs, base_methods, skip)
    splits = json.loads((TARGET / "external_person_splits.json").read_text())
    held = [r for r in recs if splits.get(f"vitalsense_{r['person']}") == "test"]
    c_out, d_out = variants_c_d([r["radar"] for r in held], [r["sign"] for r in held])
    for r, c, d in zip(held, c_out, d_out):
        r["variant_c_live"], r["variant_d_6s"] = c, d
    held_summary = summarise(held, base_methods + ["variant_c_live", "variant_d_6s"], skip)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("summary_app.json" if args.app_input else "summary.json")).write_text(json.dumps({"min_hold_s": MIN_HOLD_S, "summary": summary, "held_out_c_d": held_summary},
                                                 indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all": summary, "held_out": held_summary}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
