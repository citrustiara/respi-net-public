#!/usr/bin/env python
"""Ablation: does the artificial data help the chosen breathing-phase network (variant A)?

Variant A (``pretrain`` in ``tools/compare_breath_phase_training.py``) pretrains the TCN on the belt signals plus
their time-stretched noisy copies plus 300 min of synthetic A121 signal (``dataset_pretrain_v1.npz``), then
fine-tunes on the real A121 recordings plus their copies (``dataset_finetune_v1.npz``).  Variant ``noart`` trains
the same network the same way on the same datasets with every artificial window left out of the *training* split:

    prebelt   pretraining set, ``--exclude-runs '__x|^synthetic_'`` (copies are ``<run>__x<stretch>``, synthetic
              runs ``synthetic_NNNN``; see ``tools/build_artificial_data.py``) -- belt signals only
    noart     fine-tuning set from the ``prebelt`` weights, same ``--exclude-runs`` -- real A121 only

Validation and test windows are real in both datasets anyway, so the epoch selection and the scoring see exactly
the windows variant A saw.  Architecture, inputs, class weighting (computed from the kept training windows, as for
variant ``real``), ``--augment`` (random depth scaling and shift), epochs, patience, decoding and device are A's.
Nothing new is exported: the existing datasets are only read.

Runs: the leave-one-session-out folds of ``tools/crossval_breath_phase_training.py`` (4 folds x 3 seeds) into
``runs/breath_phase/noart_v1/<fold>/`` and the fixed split (3 seeds) into ``runs/breath_phase/noart_v1/fixed/``.
Scoring: the cross-validation exactly as that script (held-out session pooled over folds, live smoother and
Viterbi; validation macro-F1 of the live smoother), and the fixed-split models on the external sets exactly as
``tools/breath_external_test.py`` / ``tools/breath_external_vitalsense.py`` (3 seeds averaged, Viterbi over each
whole recording), variant A side by side, recomputed from its saved models.

    uv run --extra ml python tools/noart_ablation.py --workers 2
    uv run --extra ml python tools/noart_ablation.py --summary-only
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

from compare_breath_phase_training import COMMON, DATA_DIR, DEVICE, TRAIN_SCRIPT, _mean_std
from crossval_breath_phase_training import CV_DIR, DATA_CV, FOLDS, detector_paths, held_out, model_paths, score
from train_breath_phase_model import _jsonable, load_windows

OUT = ROOT / "runs" / "breath_phase" / "noart_v1"
A_FIXED = ROOT / "runs" / "breath_phase" / "compare_v1"
EXCLUDE = r"__x|^synthetic_"
MODEL = "tcn"
SEEDS = (0, 1, 2)


def datasets(setup: str) -> tuple[Path, Path]:
    base = DATA_DIR if setup == "fixed" else DATA_CV / setup
    return base / "dataset_pretrain_v1.npz", base / "dataset_finetune_v1.npz"


def folder(setup: str, stage: str, seed: int) -> Path:
    return OUT / setup / f"{stage}_{MODEL}_s{seed}"


def a_folder(setup: str, seed: int) -> Path:
    return (A_FIXED if setup == "fixed" else CV_DIR / setup) / f"pretrain_{MODEL}_s{seed}"


def command(setup: str, stage: str, seed: int) -> list[str]:
    pretrain, finetune = datasets(setup)
    run = folder(setup, stage, seed)
    out = [sys.executable, str(TRAIN_SCRIPT), str(pretrain if stage == "prebelt" else finetune), "--model", MODEL,
           "--seed", str(seed), "--device", DEVICE[MODEL], "--out-dir", str(run.parent), "--name", run.name,
           "--overwrite", *COMMON, "--exclude-runs", EXCLUDE]
    if stage == "noart":
        out += ["--init", str(folder(setup, "prebelt", seed) / "model.pt")]
    return out


def run_stage(setup: str, stage: str, seed: int, threads: int, lock: threading.Lock) -> None:
    run = folder(setup, stage, seed)
    if (run / "model.pt").exists():
        return
    run.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads), "PYTHONUNBUFFERED": "1",
           "PYTORCH_ENABLE_MPS_FALLBACK": "1"}
    started = time.perf_counter()
    with lock:
        print(f"[{time.strftime('%H:%M:%S')}] start {setup}/{run.name}", flush=True)
    log = run.parent / f"{run.name}.log"
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(command(setup, stage, seed), cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    with lock:
        status = "done" if result.returncode == 0 else f"FAILED ({result.returncode}), see {log}"
        print(f"[{time.strftime('%H:%M:%S')}] {status} {setup}/{run.name} in {(time.perf_counter() - started) / 60:.1f} min", flush=True)
    if result.returncode:
        raise RuntimeError(f"{setup}/{run.name} failed; see {log}")


def train_all(setups: list[str], seeds: list[int], workers: int, threads: int) -> None:
    lock = threading.Lock()
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(lambda s=s, k=k: (run_stage(s, "prebelt", k, threads, lock), run_stage(s, "noart", k, threads, lock)))
                   for k in seeds for s in setups]
        failures = [f.exception() for f in futures if f.exception()]
    if failures:
        raise SystemExit(f"{len(failures)} chain(s) failed: {failures}")


# ---------------------------------------------------------------- cross-validation


def crossval(seeds: list[int]) -> dict[str, Any]:
    """``crossval_breath_phase_training.summarise`` for A and noart (and the detector), from the saved models."""

    variants = {"A": a_folder, "noart": lambda fold, seed: folder(fold, "noart", seed)}
    per_fold: dict[str, Any] = {}
    pooled: dict[str, dict[str, dict[int, list]]] = {}
    validation: dict[str, dict[int, list[float]]] = {name: {} for name in variants}
    best_epochs: dict[str, list] = {name: [] for name in variants}
    fs = 20.0
    for fold in FOLDS:
        data = load_windows(datasets(fold)[1])
        fs = data.fs
        index = held_out(data, fold)
        y, start, run = data.y[index], data.start_s[index], data.run_id[index]
        sources: dict[str, dict[int, dict[str, np.ndarray]]] = {"detector": {0: detector_paths(data, index)}}
        for name, where in variants.items():
            sources[name] = {}
            for seed in seeds:
                path = where(fold, seed)
                if not (path / "model.pt").exists():
                    continue
                sources[name][seed] = model_paths(path, data, index)
                metrics = json.loads((path / "metrics.json").read_text())
                validation[name].setdefault(seed, []).append(metrics["splits"]["val"]["online"]["macro_f1"])
                best_epochs[name].append((fold, seed, metrics.get("best_epoch"), metrics.get("train_windows")))
        per_fold[fold] = {}
        for name, by_seed in sources.items():
            if not by_seed:
                continue
            per_fold[fold][name] = {}
            for decoding in ("online", "viterbi"):
                rows = [score(y, paths[decoding], start, run, fs) for paths in by_seed.values()]
                per_fold[fold][name][decoding] = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
                per_fold[fold][name][decoding]["accuracy_per_seed"] = [r["accuracy"] for r in rows]
                for seed, paths in by_seed.items():
                    pooled.setdefault(name, {}).setdefault(decoding, {}).setdefault(seed, []).append((y, paths[decoding], start, run))
        print(f"cv fold {fold} scored", flush=True)
    overall: dict[str, Any] = {}
    for name, decodings in pooled.items():
        overall[name] = {}
        for decoding, by_seed in decodings.items():
            complete = {seed: parts for seed, parts in by_seed.items() if len(parts) == len(FOLDS)}
            rows = {seed: score(*(np.concatenate([part[k] for part in parts]) for k in range(4)), fs) for seed, parts in complete.items()}
            if not rows:
                continue
            keys = list(next(iter(rows.values())))
            overall[name][decoding] = {
                **{key: _mean_std([r[key] for r in rows.values()])[0] for key in keys},
                **{f"{key}_std": _mean_std([r[key] for r in rows.values()])[1] for key in keys},
                "per_seed": {seed: {k: r[k] for k in ("accuracy", "macro_f1", "f1_hold", "boundary_error_s", "false_per_min", "holds_found")}
                             for seed, r in rows.items()},
                "seeds": len(rows),
            }
    val = {}
    for name, by_seed in validation.items():
        complete = {seed: v for seed, v in by_seed.items() if len(v) == len(FOLDS)}
        if complete:
            every = [x for v in complete.values() for x in v]
            seed_means = [float(np.mean(v)) for v in complete.values()]
            val[name] = {"mean": float(np.mean(every)), "per_seed_mean_over_folds": seed_means, "seed_std": float(np.std(seed_means)),
                         "per_fold_mean_over_seeds": {fold: float(np.mean([v[i] for v in complete.values()])) for i, fold in enumerate(FOLDS)}}
    return {"overall": overall, "per_fold": per_fold, "validation_macro_f1": val, "best_epochs": best_epochs}


def fixed_split(seeds: list[int]) -> dict[str, Any]:
    """Validation and test of the fixed split from each run's metrics.json (live smoother)."""

    out = {}
    for name, where in (("A", lambda s: a_folder("fixed", s)), ("noart", lambda s: folder("fixed", "noart", s))):
        rows = [json.loads((where(s) / "metrics.json").read_text()) for s in seeds if (where(s) / "metrics.json").exists()]
        if rows:
            out[name] = {f"{split}_{key}": [m["splits"][split]["online"][key] for m in rows]
                         for split in ("val", "test") for key in ("macro_f1", "accuracy")}
    return out


# ---------------------------------------------------------------- external sets


def external(seeds: list[int]) -> dict[str, Any]:
    """The external recordings prepared exactly as breath_external_test / _vitalsense; A and noart, ensemble and per seed."""

    import torch

    import breath_external_test as bet
    import breath_external_vitalsense as bev
    from respi_net.chest_signal import light_filter
    from respi_net.nn_dataset import causal_normalise
    from respi_net.phase_baseline import detect_phases
    from respi_net.phase_metrics import transition_log_matrix
    from respi_net.phase_model import load_checkpoint
    from train_breath_phase_model import viterbi_windows

    recs = bet.recordings()
    for r in bev.recordings():
        recs.append(r)  # dataset "vitalsense"
    for r in recs:  # identical to breath_external_test.main
        ref = light_filter(r["reference"] if r["reference_up_is_inhale"] else -r["reference"], bet.FS)
        chest = light_filter(r["radar"], bet.FS)
        pol = bet.radar_polarity(chest)
        chest = chest * (pol if pol != 0 else 1)
        ref = np.roll(ref, -bet.lag_samples(chest, ref))
        r["chest"], r["labels"] = chest, detect_phases(ref, bet.FS)
    print(f"external: {len(recs)} recordings prepared", flush=True)
    result: dict[str, Any] = {}
    for name, where in (("A", lambda s: a_folder("fixed", s)), ("noart", lambda s: folder("fixed", "noart", s))):
        loaded = [load_checkpoint(where(s) / "model.pt") for s in seeds]
        models = [m for m, _ in loaded]
        transitions = transition_log_matrix(math.log(loaded[0][1]["decoding"]["switch_prob"]))
        ensemble, single = [], {s: [] for s in seeds}
        with torch.no_grad():  # bet.network_paths, keeping each seed's log-probabilities too
            for r in recs:
                chest = r["chest"]
                feats = np.vstack([chest, np.gradient(chest) * bet.FS, np.zeros_like(chest)])
                x = torch.from_numpy(causal_normalise(feats, bet.FS))[None]
                stacked = torch.stack([torch.log_softmax(m(x), dim=1) for m in models])
                lp = (torch.logsumexp(stacked, dim=0) - math.log(len(models))).numpy()
                ensemble.append(viterbi_windows(lp, transitions)[0])
                for s, part in zip(seeds, stacked.numpy()):
                    single[s].append(viterbi_windows(part, transitions)[0])
        result[name] = {}
        for dataset in ("schellenberger", "shi", "vitalsense"):
            pick = [i for i, r in enumerate(recs) if r["dataset"] == dataset]
            ys = [recs[i]["labels"] for i in pick]
            row = bet.score(ys, [ensemble[i] for i in pick])
            per_seed = {s: bet.score(ys, [single[s][i] for i in pick]) for s in seeds}
            row["per_seed"] = {s: {k: v[k] for k in ("accuracy", "macro_f1", "holds_found")} | {"f1_hold": v["f1"].get("hold", math.nan)}
                               for s, v in per_seed.items()}
            result[name][dataset] = row
        print(f"external: {name} scored", flush=True)
    return result


# ---------------------------------------------------------------- report


def markdown(summary: dict[str, Any]) -> str:
    cv, ext, val = summary["crossval"]["overall"], summary["external"], summary["crossval"]["validation_macro_f1"]
    lines = ["## Cross-validation (4 held-out sessions pooled, 3 seeds; mean ± std over seeds)\n",
             "| metric | A (with artificial data) | noart |", "|---|---|---|"]

    def pm(name: str, decoding: str, key: str, scale: float = 1.0, digits: int = 3) -> str:
        row = cv.get(name, {}).get(decoding)
        if not row:
            return "-"
        return f"{scale * row[key]:.{digits}f} ± {scale * row[f'{key}_std']:.{digits}f}"

    lines.append("| validation macro-F1 (live; selection criterion) | "
                 + " | ".join(f"{val[n]['mean']:.3f} ± {val[n]['seed_std']:.3f}" if n in val else "-" for n in ("A", "noart")) + " |")
    for label, decoding, key, scale, digits in (("test accuracy % live", "online", "accuracy", 100, 1),
                                                ("test accuracy % Viterbi", "viterbi", "accuracy", 100, 1),
                                                ("test macro-F1 live", "online", "macro_f1", 1, 3),
                                                ("hold F1 live", "online", "f1_hold", 1, 2),
                                                ("boundary error s live", "online", "boundary_error_s", 1, 2),
                                                ("false boundaries /min live", "online", "false_per_min", 1, 1)):
        lines.append(f"| {label} | {pm('A', decoding, key, scale, digits)} | {pm('noart', decoding, key, scale, digits)} |")
    det = cv.get("detector", {}).get("online")
    if det:
        lines.append(f"\nRule-based detector (realtime) on the same windows: accuracy {100 * det['accuracy']:.1f}%.\n")
    lines += ["Per seed (pooled test, live accuracy %):", ""]
    for name in ("A", "noart"):
        if name in cv:
            per = cv[name]["online"]["per_seed"]
            lines.append(f"- {name}: " + ", ".join(f"s{s} {100 * r['accuracy']:.1f}" for s, r in per.items())
                         + f"; validation macro-F1 per seed " + ", ".join(f"{v:.3f}" for v in val.get(name, {}).get("per_seed_mean_over_folds", [])))
    lines += ["", "Per held-out session, live accuracy % (mean over seeds):", "", "| session | A | noart | detector |", "|---|---|---|---|"]
    for fold, rows in summary["crossval"]["per_fold"].items():
        lines.append(f"| {fold} | " + " | ".join(f"{100 * rows[n]['online']['accuracy']:.1f}" if n in rows else "-" for n in ("A", "noart", "detector")) + " |")
    lines += ["", "## External sets (fixed-split models, 3 seeds averaged, Viterbi over each whole recording)\n",
              "| set | variant | accuracy % | macro-F1 | hold F1 | holds >= 5 s found | accuracy % per seed |", "|---|---|---|---|---|---|---|"]
    for dataset in ("schellenberger", "shi", "vitalsense"):
        for name in ("A", "noart"):
            row = ext.get(name, {}).get(dataset)
            if row:
                seeds = ", ".join(f"{100 * r['accuracy']:.1f}" for r in row["per_seed"].values())
                lines.append(f"| {dataset} | {name} | {100 * row['accuracy']:.1f} | {row['macro_f1']:.3f} | {row['f1'].get('hold', math.nan):.2f} | "
                             f"{row['holds_found']} of {row['holds']} | {seeds} |")
    fixed = summary.get("fixed_split", {})
    if fixed:
        lines += ["", "## Fixed split (metrics.json, live smoother, per seed)\n", "| variant | val macro-F1 | test accuracy |", "|---|---|---|"]
        for name, row in fixed.items():
            lines.append(f"| {name} | {', '.join(f'{v:.3f}' for v in row['val_macro_f1'])} | {', '.join(f'{100 * v:.1f}' for v in row['test_accuracy'])} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--setups", default=",".join([*FOLDS, "fixed"]))
    parser.add_argument("--workers", type=int, default=2, help="training processes at once")
    parser.add_argument("--threads", type=int, default=1, help="OMP/MKL threads per training process")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--no-external", action="store_true")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s]
    setups = [s for s in args.setups.split(",") if s]
    import torch

    torch.set_num_threads(2)
    if not args.summary_only:
        train_all(setups, seeds, args.workers, args.threads)
    summary = {"exclude_runs": EXCLUDE, "seeds": seeds, "crossval": crossval(seeds), "fixed_split": fixed_split(seeds)}
    summary["external"] = {} if args.no_external else external(seeds)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2) + "\n", encoding="utf-8")
    table = markdown(summary)
    (OUT / "summary.md").write_text(table, encoding="utf-8")
    print(table)
    print(f"wrote {OUT / 'summary.json'} and summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
