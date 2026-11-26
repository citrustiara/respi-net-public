#!/usr/bin/env python
"""The offline phase networks of ``tools/phase_context_offline.py`` and the offline rules against the coach's cues.

On-command A121 runs (the 2 m retest and the A121 files of the HB100 range session) were recorded with a breathing
coach: 10 s free breathing, 2 s inhale / 3 s exhale cues, one 15 s hold after an exhale, more cued breaths.  Two
references, neither made by the rule detector:

* ``coach`` -- the stored labels: cue phases shifted by the run's lag and their boundaries snapped to the radar's own
  turning points (``tools/build_breath_phase_labels.py``);
* ``cue`` -- the cue phases shifted by the run's lag only (no snapping to the signal).

Test runs (2m_02, 2m_07, 2m_09) and validation runs (run_05, run_07, run_08; the epoch was chosen on their
detector-free coach labels too) are reported apart.  For the cued hold: found (>= half predicted hold), start and end
error of the predicted hold run that overlaps it, and false holds >= 2 s that touch no cued hold.

    .venv/bin/python tools/phase_context_cues.py
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np
import pandas as pd

import phase_context_offline as ctx
import phase_target_tcn as base
from respi_net.breathing import load_pattern

FS = ctx.FS
HOLD, IGNORE = ctx.HOLD, ctx.IGNORE
RUNS = {"test": ["a121_2m_02_pf", "a121_2m_07_p0", "a121_2m_09_n0"],
        "val": ["a121_run_05_30cm", "a121_run_07_60cm", "a121_run_08_100cm"]}
METHODS = ["0s", "3s", "6s", "12.7s"]


def cues_for(name: str) -> list[dict]:
    if name.startswith("a121_2m_"):
        return json.loads((base.GUIDED_RAW["a121_2m_"] / "manifest.json").read_text())["breathing_cues"]
    step = int(name.split("_")[2])
    paths = sorted(base.GUIDED_RAW["a121_run_"].glob(f"run_{step:02d}_*_cues.csv"))
    if paths:
        return pd.read_csv(paths[0])[["start_s", "end_s", "kind"]].to_dict("records")
    # The range experiment wrote this fixed protocol to each cue CSV.
    return [asdict(phase) for phase in load_pattern("paced_12_hold").phases]


def cue_labels(time_s: np.ndarray, cues: list[dict], lag_s: float) -> np.ndarray:
    from respi_net.breath_phases import merge_holds
    from respi_net.label_alignment import cue_phases

    labels = np.full(len(time_s), IGNORE, np.int8)
    for ph in cue_phases(cues):
        labels[(time_s >= ph.start_s + lag_s) & (time_s < ph.end_s + lag_s)] = ph.label
    return merge_holds(labels).astype(np.int8)


def hold_timing(ref: np.ndarray, p: np.ndarray) -> list[dict]:
    out = []
    for a, b in base.segments(ref, HOLD):
        runs = [(c, d) for c, d in base.segments(p, HOLD) if c < b and d > a]
        found = bool(np.mean(p[a:b] == HOLD) >= 0.5)
        if runs:
            c, d = max(runs, key=lambda r: min(r[1], b) - max(r[0], a))
            out.append({"found": found, "start_err_s": (c - a) / FS, "end_err_s": (d - b) / FS, "cued_s": (b - a) / FS})
        else:
            out.append({"found": False, "start_err_s": None, "end_err_s": None, "cued_s": (b - a) / FS})
    return out


def false_holds(ref: np.ndarray, p: np.ndarray, min_s: float = 2.0) -> int:
    near = np.zeros(len(ref), bool)
    for a, b in base.segments(ref, HOLD):
        near[max(0, a - int(FS)) : b + int(FS)] = True
    return sum(int((d - c) / FS >= min_s and not near[c:d].any()) for c, d in base.segments(p, HOLD))


def main() -> int:
    import torch
    from respi_net.nn_dataset import load_run
    from respi_net.phase_baseline import detect_phases
    from respi_net.phase_metrics import guard_boundaries, score_phases, transition_log_matrix
    from respi_net.phase_model import load_checkpoint

    torch.set_num_threads(2)
    models = {}
    for name in METHODS:
        loaded = [load_checkpoint(ctx.OUT / f"shift_{name}_s{s}" / "model.pt") for s in ctx.SEEDS]
        models[name] = ([m for m, _ in loaded], ctx.SHIFTS[name],
                        transition_log_matrix(math.log(loaded[0][1]["decoding"]["switch_prob"])))
    start = int(round(ctx.RF / FS * FS))
    rows, result = [], {}
    for split, names in RUNS.items():
        acc: dict = {}
        for name in names:
            run = load_run(base.RUNS_A121 / f"{name}.npz")
            orig = load_run(base.GUIDED_RUNS / f"{name}.npz")
            end = len(run.labels) - ctx.MAX_SHIFT
            refs = {"coach": run.labels[:end].copy(),
                    "cue": cue_labels(orig.time_s[: len(run.labels)], cues_for(name), float(orig.meta["lag_s"]))[:end]}
            for r in refs.values():
                r[:start] = IGNORE
            preds = {}
            for m, (nets, d, tr) in models.items():
                lp = np.logaddexp.reduce(np.stack([ctx.log_probs(net, run, d, end) for net in nets]), axis=0) - math.log(len(nets))
                preds[m] = ctx.decode_all(lp, tr)["viterbi"]
            preds["rules"] = detect_phases(run.features[0], run.fs, causal=False)[:end]
            for ref_name, ref in refs.items():
                keep = ref != IGNORE
                # sample scores with the default boundary guard; hold timing and false holds on the unguarded reference
                refg = guard_boundaries(ref, FS)
                scored = refg != IGNORE
                for m, p in preds.items():
                    key = (ref_name, m)
                    acc.setdefault(key, {"y": [], "p": [], "holds": [], "false": 0})
                    pp = np.where(keep, p, IGNORE)
                    acc[key]["y"].append(refg[scored & (p != IGNORE)])
                    acc[key]["p"].append(p[scored & (p != IGNORE)])
                    acc[key]["holds"] += hold_timing(ref, p)
                    acc[key]["false"] += false_holds(ref, pp)
                    s = score_phases(refg[scored & (p != IGNORE)], p[scored & (p != IGNORE)])
                    rows.append({"split": split, "run": name, "reference": ref_name, "method": m,
                                 "accuracy": s.accuracy, "macro_f1": s.macro_f1, **{f"hold_{k}": v for k, v in hold_timing(ref, p)[0].items()}})
        out = {}
        for (ref_name, m), a in acc.items():
            s = score_phases(np.concatenate(a["y"]), np.concatenate(a["p"]))
            st = [h["start_err_s"] for h in a["holds"] if h["start_err_s"] is not None]
            en = [h["end_err_s"] for h in a["holds"] if h["end_err_s"] is not None]
            out[f"{ref_name}|{m}"] = {"accuracy": s.accuracy, "macro_f1": s.macro_f1,
                                      "f1_hold": s.per_class.get("hold", {}).get("f1"),
                                      "found": sum(h["found"] for h in a["holds"]), "holds": len(a["holds"]),
                                      "false_holds_2s": a["false"],
                                      "start_err_s": st, "end_err_s": en}
        result[split] = out
    ctx.OUT.mkdir(parents=True, exist_ok=True)
    (ctx.OUT / "cues.json").write_text(json.dumps(result, indent=1, default=float))
    pd.DataFrame(rows).to_csv(ctx.OUT / "cues_per_run.csv", index=False)
    for split, out in result.items():
        print(f"\n### {split}")
        print("| odniesienie | metoda | dokładność | macro-F1 | F1 pauzy | pauzy | fałszywe ≥ 2 s | błąd początku [s] | błąd końca [s] |")
        print("|---|---|---|---|---|---|---|---|---|")
        for key, v in out.items():
            ref_name, m = key.split("|")
            fmt = lambda xs: ", ".join(f"{x:+.2f}" for x in xs) or "–"
            print(f"| {ref_name} | {m} | {100 * v['accuracy']:.1f}% | {v['macro_f1']:.3f} | {v['f1_hold'] or 0:.3f} | "
                  f"{v['found']}/{v['holds']} | {v['false_holds_2s']} | {fmt(v['start_err_s'])} | {fmt(v['end_err_s'])} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
