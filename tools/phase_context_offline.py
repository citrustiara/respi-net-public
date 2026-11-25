#!/usr/bin/env python
"""Does the phase TCN gain from seeing the signal after the frame it labels?  Offline (after-recording) variant.

The network's receptive field stays 509 frames (25.4 s).  Shifting the labels by ``d`` frames during training makes
the output at frame t describe frame t - d, so the network sees d frames after the labelled one and 508 - d before
it.  Everything else is the same for every shift: the starting weights (``target_v1/stage1_external``), the A121 and
external windows of the earlier pilot, the class weights, the augmentation, the learning rate, and the frames that
are scored -- a label counts only where every shift has its whole receptive field inside the window or recording.

* the epoch is chosen on validation with the offline decoder (Viterbi over each window), never on test;
* three seeds per shift (training order, augmentation, dropout; the data are fixed);
* test: whole recordings, three decodings -- per-frame argmax, Viterbi, Viterbi with holds under 2 s (the shortest
  hold in the labels) absorbed; the offline rules (``detect_phases``) on the same input and the same frames, on A121
  and on the external held-out people; false holds counted from 2 s (main) and from 1 s;
* paired bootstrap over recordings for the difference to the rules.

    .venv/bin/python tools/phase_context_offline.py train-all --workers 3
    .venv/bin/python tools/phase_context_offline.py eval
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np

import phase_target_tcn as base

OUT = Path(os.environ.get("CONTEXT_OUT", ROOT / "runs" / "breath_phase" / "context_v1"))
INIT = base.OUT / "stage1_external" / "model.pt"
FS = base.FS
RF = 509  # receptive field of the TCN in frames
SHIFTS = {"0s": 0, "3s": 60, "6s": 120, "12.7s": 254}
SEEDS = (0, 1, 2)
MAX_SHIFT = max(SHIFTS.values())
EPOCHS, PATIENCE, LR = 30, 5, 1e-4
MIN_HOLD_S = 2.0
THREADS = int(os.environ.get("CONTEXT_THREADS", "2"))
IGNORE, HOLD = base.IGNORE, base.HOLD


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- data


def fixed_data():
    splits = base.a121_splits()
    a121 = {split: [base.load_run(base.RUNS_A121 / f"{name}.npz") for name, s in sorted(splits.items()) if s == split]
            for split in ("train", "val", "test")}
    return a121, base.external_runs_by_split()


def shifted(labels: np.ndarray, d: int) -> np.ndarray:
    """Window labels for shift ``d``: output frame t is trained on label t - d.  Only label frames in
    [RF - 1, W - MAX_SHIFT) are kept, so every shift is trained and scored on the same label frames, each with its
    whole receptive field inside the window."""

    width = labels.shape[-1]
    kept = np.full_like(labels, IGNORE)
    kept[:, RF - 1 : width - MAX_SHIFT] = labels[:, RF - 1 : width - MAX_SHIFT]
    out = np.full_like(labels, IGNORE)
    out[:, d:] = kept[:, : width - d]
    return out


# ---------------------------------------------------------------- training


def viterbi_macro_f1(model, X, y, smoother):  # replaces base.live_macro_f1: the epoch is chosen on offline decoding
    import torch
    import train_breath_phase_model as T
    from respi_net.phase_metrics import score_phases, transition_log_matrix

    if not len(X):
        return float("nan"), {}
    lp, _ = T.forward_split(model, X, torch.device("cpu"), 64)
    path = T.viterbi_windows(lp, transition_log_matrix(math.log(SWITCH_PROB)))
    keep = y.ravel() != IGNORE
    s = score_phases(y.ravel()[keep], path.ravel()[keep])
    return s.macro_f1, {"accuracy": s.accuracy, "macro_f1": s.macro_f1,
                        "f1": {k: v["f1"] for k, v in s.per_class.items() if v["support"]}}


SWITCH_PROB = 0.02


def train(name: str, seed: int) -> None:
    import torch
    from respi_net.phase_model import load_checkpoint

    global SWITCH_PROB
    torch.set_num_threads(THREADS)
    d = SHIFTS[name]
    SWITCH_PROB = load_checkpoint(INIT)[1]["decoding"]["switch_prob"]
    a121, external = fixed_data()
    xa, ya, _ = base.windows(a121["train"], stride_s=5)
    xe, ye, _ = base.windows(external["train"], stride_s=10)
    chosen = np.random.default_rng(7).choice(len(xe), size=min(len(xe), len(xa)), replace=False)  # as the pilot
    val_external = [r for r in external["val"] if r.meta.get("dataset") != "mmwave110"]
    xv, yv, _ = base.windows(a121["val"], stride_s=5)
    xev, yev, _ = base.windows(val_external, stride_s=20)
    base.OUT = OUT
    base.live_macro_f1 = viterbi_macro_f1
    base.train_stage(
        f"shift_{name}_s{seed}", INIT,
        np.concatenate([xa, xe[chosen]]), shifted(np.concatenate([ya, ye[chosen]]), d),
        {"a121_val": (xv, shifted(yv, d)), "external_val": (xev, shifted(yev, d))},
        epochs=EPOCHS, patience=PATIENCE, lr=LR, seed=seed,
    )


def train_all(workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(n, s) for s in SEEDS for n in SHIFTS if not (OUT / f"shift_{n}_s{s}" / "model.pt").exists()]
    running: list[tuple[subprocess.Popen, str]] = []
    while jobs or running:
        while jobs and len(running) < workers:
            n, s = jobs.pop(0)
            logf = open(OUT / f"train_shift_{n}_s{s}.log", "w")
            p = subprocess.Popen([sys.executable, __file__, "train", "--shift", n, "--seed", str(s)],
                                 stdout=logf, stderr=subprocess.STDOUT)
            running.append((p, f"{n}_s{s}"))
            log(f"started shift {n} seed {s}")
        time.sleep(10)
        for p, tag in list(running):
            if p.poll() is not None:
                running.remove((p, tag))
                log(f"finished {tag} (exit {p.returncode})")


# ---------------------------------------------------------------- evaluation


def absorb_short_holds(path: np.ndarray, fs: float, min_s: float = MIN_HOLD_S) -> np.ndarray:
    out = path.copy()
    for a, b in base.segments(out, HOLD):
        if (b - a) / fs < min_s:
            fill = out[a - 1] if a > 0 else (out[b] if b < len(out) else IGNORE)
            out[a:b] = fill
    return out


def log_probs(model, run, d: int, end: int) -> np.ndarray:
    import torch
    from respi_net.nn_dataset import causal_normalise

    with torch.inference_mode():
        x = torch.from_numpy(causal_normalise(run.features, FS)[None].astype(np.float32))
        return torch.log_softmax(model(x)[0, :, d : d + end], dim=0).numpy().T  # [end, K]


def decode_all(lp: np.ndarray, transition) -> dict[str, np.ndarray]:
    from respi_net.phase_metrics import viterbi_decode

    vit = viterbi_decode(lp, transition)
    return {"argmax": lp.argmax(1).astype(np.int64), "viterbi": vit, "viterbi_min_hold": absorb_short_holds(vit, FS)}


def score(y: np.ndarray, p: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    res, yy, pp = base.score_session(y, p, FS)
    y_raw, _ = base.session_labels(y, p, FS)  # hold events on the unguarded labels
    base.MIN_FALSE_HOLD_S = 1.0
    res["false_holds_1s"] = base.hold_events(y_raw, pp, FS)["false_holds"]
    base.MIN_FALSE_HOLD_S = MIN_HOLD_S
    return res, yy, pp


def pooled_scores(rows):
    from respi_net.phase_metrics import score_phases

    y = np.concatenate([a[a != IGNORE] for a, _, _ in rows])
    p = np.concatenate([b[a != IGNORE] for a, b, _ in rows])
    s = score_phases(y, p)
    per = [r for _, _, r in rows]
    return {"frames": int(len(y)), "accuracy": s.accuracy, "macro_f1": s.macro_f1,
            "f1_hold": s.per_class.get("hold", {}).get("f1") if np.any(y == HOLD) else None,
            "reference_holds": sum(r["reference_holds"] for r in per), "found": sum(r["found"] for r in per),
            "false_holds": sum(r["false_holds"] for r in per), "false_holds_1s": sum(r["false_holds_1s"] for r in per)}


def bootstrap_diff(rows_a, rows_b, reps: int = 1000, seed: int = 0) -> dict:
    """Paired bootstrap over recordings of pooled macro-F1 and accuracy, method a minus method b."""

    from respi_net.phase_metrics import score_phases

    rng = np.random.default_rng(seed)
    n = len(rows_a)
    diffs = {"macro_f1": [], "accuracy": []}
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        for key in diffs:
            vals = []
            for rows in (rows_a, rows_b):
                y = np.concatenate([rows[i][0][rows[i][0] != IGNORE] for i in idx])
                p = np.concatenate([rows[i][1][rows[i][0] != IGNORE] for i in idx])
                s = score_phases(y, p)
                vals.append(s.macro_f1 if key == "macro_f1" else s.accuracy)
            diffs[key].append(vals[0] - vals[1])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in diffs.items()}


def evaluate() -> None:
    import torch
    from respi_net.phase_baseline import detect_phases
    from respi_net.phase_metrics import transition_log_matrix
    from respi_net.phase_model import load_checkpoint

    torch.set_num_threads(4)
    base.WARMUP_S = RF / FS  # every shift has its whole receptive field from here on
    base.MIN_FALSE_HOLD_S = MIN_HOLD_S
    a121, external = fixed_data()
    groups = {"A121": a121["test"], "A121_belt": [r for r in a121["test"] if r.run_id.startswith("a121_belt_")]}
    for ds in sorted({r.meta["dataset"] for r in external["test"]}):
        groups[ds] = [r for r in external["test"] if r.meta["dataset"] == ds]
    models = {}
    for name, d in SHIFTS.items():
        for s in SEEDS:
            model, info = load_checkpoint(OUT / f"shift_{name}_s{s}" / "model.pt")
            models[(name, s)] = (model, d, transition_log_matrix(math.log(info["decoding"]["switch_prob"])),
                                 info["run"]["best_epoch"])
    result: dict = {"best_epochs": {f"{n}_s{s}": m[3] for (n, s), m in models.items()}, "groups": {}}
    for gname, runs in groups.items():
        rows: dict[str, list] = {}
        for run in runs:
            end = len(run.labels) - MAX_SHIFT
            if end <= RF:
                continue
            y = run.labels[:end]
            per_shift_lp = {}
            for (name, s), (model, d, tr, _) in models.items():
                lp = log_probs(model, run, d, end)
                per_shift_lp.setdefault(name, []).append(lp)
                for dec, p in decode_all(lp, tr).items():
                    rows.setdefault(f"{name}|s{s}|{dec}", []).append(score(y, p))
            for name, lps in per_shift_lp.items():  # three seeds averaged in probability
                lp = np.logaddexp.reduce(np.stack(lps), axis=0) - math.log(len(lps))
                for dec, p in decode_all(lp, models[(name, 0)][2]).items():
                    rows.setdefault(f"{name}|ens|{dec}", []).append(score(y, p))
            rules = detect_phases(run.features[0], run.fs, causal=False)[:end]
            rows.setdefault("rules_offline", []).append(score(y, rules))
        out = {k: pooled_scores([(yy, pp, r) for r, yy, pp in v]) for k, v in rows.items()}
        boot = {}
        ref = [(yy, pp) for _, yy, pp in rows["rules_offline"]]
        for name in SHIFTS:
            for dec in ("viterbi", "viterbi_min_hold"):
                boot[f"{name}|ens|{dec}"] = bootstrap_diff([(yy, pp) for _, yy, pp in rows[f"{name}|ens|{dec}"]], ref,
                                                           reps=300 if len(ref) > 40 else 1000)
        result["groups"][gname] = {"recordings": len(rows["rules_offline"]), "pooled": out, "bootstrap_vs_rules": boot}
        log(f"{gname}: {len(rows['rules_offline'])} recordings")
        (OUT / "results.json").write_text(json.dumps(result, indent=1, default=float))
    log(f"wrote {OUT / 'results.json'}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--shift", choices=list(SHIFTS), required=True)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=None)
    ta = sub.add_parser("train-all")
    ta.add_argument("--workers", type=int, default=3)
    sub.add_parser("eval")
    args = ap.parse_args(argv)
    if args.cmd == "train":
        global EPOCHS
        EPOCHS = args.epochs or EPOCHS
        train(args.shift, args.seed)
    elif args.cmd == "train-all":
        train_all(args.workers)
    else:
        evaluate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
