#!/usr/bin/env python
"""Does training on artificial short pauses teach the breathing-phase network the spontaneous pauses of free breathing?

The chosen network (TCN, pretraining + fine-tuning) finds holds on command (F1 0.90) but not the short spontaneous
pauses of free breathing (F1 0.26 on the belt part of the test split; 49% of pause samples recognised, 31% taken
for exhale).  Its training data hold plenty of pauses, but long, cued ones; the free-breathing radar + belt runs have
only a few, mostly 1.5-5 s.  Here every *training* radar + belt run (and its belt trace, for pretraining) gets two
extra copies with artificial pauses spliced in at breath turning points:

* about one pause per 30 s of breathing (gaps drawn 15-45 s), 75% after an exhale, 25% after an inhale;
* length log-uniform 1.5-8 s, like the labelled spontaneous pauses of these sessions;
* the chest stays at the turning-point level with a slight drift (up to 10% of the breath size, measured without the
  body drift below 0.05 Hz) plus real radar noise from the coach runs' training holds
  (:func:`build_artificial_data.training_noise_bank`), scaled so its part above 1 Hz (heartbeat, sensor noise) is as
  strong as the run's own, x0.8-1.25; velocity is the derivative of that, echo strength stays at its turning-point
  value with the run's own small fluctuation;
* the pause is labelled hold, 0.15 s at each edge masked; the rest of the run is unchanged (it is shifted later).

The copies are exported as an addition and merged with the existing datasets (``merge_window_datasets``), for the
fixed split and for each fold of the cross-validation (``tools/crossval_breath_phase_training.py``), in
``data/processed/breath_phases/pauses/<setup>/``.  Then TCN pretraining + fine-tuning, three seeds, exactly as the
chosen network, in ``runs/breath_phase/pauses_v1/<setup>/``.

Decision rule, fixed before any result: the pause variant replaces the chosen network only if its mean validation
macro-F1 (live smoother) over the four folds beats the chosen variant's (0.896, ``crossval_v1/summary.json``).
The test split, the cross-validation test sessions and the external sets (Schellenberger et al. holds >= 5 s) are
reported, never used to choose.

Training runs two models at once, the second only while the machine is not busy (local language model or load,
:mod:`machine_load`), at low priority and one CPU thread each.

    .venv/bin/python tools/pause_experiment.py preview   # figure of inserted pauses to check by eye
    .venv/bin/python tools/pause_experiment.py build
    .venv/bin/python tools/pause_experiment.py train
    .venv/bin/python tools/pause_experiment.py score
    .venv/bin/python tools/pause_experiment.py all       # build, train, score
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np

import build_artificial_data as builder
from respi_net.artificial_runs import breath_size
from respi_net.breath_phases import EXHALE, HOLD, IGNORE, INHALE, label_runs
from respi_net.nn_dataset import LabelledRun, export_dataset, runs_in

DATA = builder.OUT / "pauses"
RUNS = ROOT / "runs" / "breath_phase" / "pauses_v1"
SETUPS = ("main", "side80", "lens140", "side50", "phone50")
COPIES = 2
GAP_S = (15.0, 45.0)
LENGTH_S = (1.5, 8.0)
AFTER_EXHALE = 0.75
NOISE_SCALE = (0.8, 1.25)
DRIFT_RATIO = 0.10
EDGE_S = 0.15
MODEL = "tcn"
SEEDS = (0, 1, 2)
# chosen variant (pretrain) in crossval_v1: mean validation macro-F1, live, default tolerance (crossval_v1/summary.json)
CHOSEN_VALIDATION = round(json.loads((ROOT / "runs" / "breath_phase" / "crossval_v1" / "summary.json").read_text())
                          ["validation_macro_f1"]["pretrain"], 3)


# ------------------------------------------------------------------ pauses


def highpass(x: np.ndarray, cutoff_hz: float, fs: float) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    return sosfiltfilt(butter(2, cutoff_hz, "highpass", fs=fs, output="sos"), np.asarray(x, dtype=float))


def turning_points(labels: np.ndarray, before: int, after: int) -> list[int]:
    """Sample indices where a ``before`` phase gives way to an ``after`` phase (through masked samples if any)."""

    runs = [(start, stop, label) for start, stop, label in label_runs(labels)]
    points = []
    for (s0, e0, l0), (s1, e1, l1), *rest in zip(runs, runs[1:], runs[2:] + [None]):
        if l0 == before and l1 == after:
            points.append(e0)
        elif l0 == before and l1 == IGNORE and rest and rest[0] is not None and rest[0][2] == after and e1 - s1 < 20:
            points.append((s1 + e1) // 2)
    return points


def with_pauses(run: LabelledRun, bank, rng: np.random.Generator, copy: int) -> LabelledRun:
    """A copy of ``run`` with artificial pauses spliced in at turning points (see the module docstring)."""

    fs = run.fs
    chest, velocity, echo = (run.features[k].astype(float) for k in range(3))
    size = breath_size(highpass(chest, 0.05, fs))
    run_noise = float(np.std(highpass(chest, 1.0, fs)))
    echo_jitter = float(np.std(np.diff(echo)) / math.sqrt(2)) if np.any(echo) else 0.0
    after_exhale = turning_points(run.labels, EXHALE, INHALE)
    after_inhale = turning_points(run.labels, INHALE, EXHALE)
    candidates = sorted([(p, "exhale") for p in after_exhale] + [(p, "inhale") for p in after_inhale])

    chosen: list[tuple[int, str, int]] = []
    next_at = rng.uniform(*GAP_S) * fs
    for point, kind in candidates:
        if point < next_at or point < 2 * fs or point > len(chest) - 2 * fs:
            continue
        near_hold = np.any(run.labels[max(0, point - int(fs)): point + int(fs)] == HOLD)
        if near_hold or rng.random() > (AFTER_EXHALE if kind == "exhale" else 1 - AFTER_EXHALE) * 1.6:
            continue
        length = int(round(math.exp(rng.uniform(*np.log(LENGTH_S))) * fs))
        chosen.append((point, kind, length))
        next_at = point + rng.uniform(*GAP_S) * fs

    pieces_f, pieces_y, last = [], [], 0
    edge = int(round(EDGE_S * fs))
    for point, kind, length in chosen:
        pieces_f.append(np.vstack([chest[last:point], velocity[last:point], echo[last:point]]))
        pieces_y.append(run.labels[last:point])
        level = chest[point - 1]
        noise = bank.sample(length, rng)
        bank_noise = float(np.std(highpass(noise, 1.0, fs))) if length > 30 else float(np.std(noise))
        noise = noise / (bank_noise or 1.0) * run_noise * math.exp(rng.uniform(*np.log(NOISE_SCALE)))
        drift = np.linspace(0.0, rng.uniform(-DRIFT_RATIO, DRIFT_RATIO) * size, length)
        noise = noise - noise[0]  # start exactly at the turning-point level
        segment = level + drift + noise
        # end where the run continues, so the splice has no step
        segment += np.linspace(0.0, chest[point] - segment[-1], length) if point < len(chest) else 0.0
        seg_velocity = np.gradient(segment) * fs
        seg_echo = echo[point - 1] + rng.normal(0.0, echo_jitter, length) if echo_jitter else np.full(length, echo[point - 1])
        labels = np.full(length, HOLD, dtype=run.labels.dtype)
        labels[:edge] = IGNORE
        labels[-edge:] = IGNORE
        pieces_f.append(np.vstack([segment, seg_velocity, seg_echo]))
        pieces_y.append(labels)
        last = point
    pieces_f.append(np.vstack([chest[last:], velocity[last:], echo[last:]]))
    pieces_y.append(run.labels[last:])
    features = np.hstack(pieces_f).astype(np.float32)
    labels = np.concatenate(pieces_y).astype(run.labels.dtype)
    time_s = (run.time_s[0] + np.arange(labels.size) / fs).astype(run.time_s.dtype)
    meta = {**run.meta, "pauses_from": run.run_id, "pauses": len(chosen),
            "pause_s": round(sum(c[2] for c in chosen) / fs, 1),
            "pauses_after_exhale": sum(1 for c in chosen if c[1] == "exhale")}
    return replace(run, run_id=f"{run.run_id}__pauses{copy}", time_s=time_s, features=features, labels=labels, meta=meta)


def pause_copies(runs: list[LabelledRun], bank, seed: int) -> list[LabelledRun]:
    copies = []
    for run in runs:
        for copy in range(COPIES):
            run_seed = seed + copy + int.from_bytes(hashlib.sha256(run.run_id.encode()).digest()[:4], "little")
            copies.append(with_pauses(run, bank, np.random.default_rng(run_seed), copy))
    return copies


# ------------------------------------------------------------------- data


def fold_splits(setup: str) -> dict[str, str]:
    if setup == "main":
        return dict(builder.BELT_SESSION_SPLITS)
    from crossval_breath_phase_training import FOLDS

    test, val = FOLDS[setup]
    return {test: "test", val: "val"}


def base_paths(setup: str) -> tuple[Path, Path]:
    if setup == "main":
        return builder.OUT / "dataset_pretrain_v1.npz", builder.OUT / "dataset_finetune_v1.npz"
    from crossval_breath_phase_training import DATA_CV

    return DATA_CV / setup / "dataset_pretrain_v1.npz", DATA_CV / setup / "dataset_finetune_v1.npz"


def noise_bank():
    coach = list(runs_in(builder.OUT / "runs"))
    coach_splits = builder.reference_splits(builder.OUT / "dataset_coach_v1.npz", coach)
    return builder.training_noise_bank(coach, coach_splits)


def training_runs(setup: str) -> tuple[list[LabelledRun], list[LabelledRun]]:
    splits = fold_splits(setup)
    sessions = [r for r in runs_in(builder.BELT_SESSIONS) if builder.belt_session_split(r.run_id, splits) == "train"]
    traces = [r for r in runs_in(builder.BELT_SESSION_TRACES) if builder.belt_session_split(r.run_id, splits) == "train"]
    return sessions, traces


def build(setups: list[str]) -> dict[str, Any]:
    bank = noise_bank()
    report: dict[str, Any] = {}
    for setup in setups:
        out = DATA / setup
        out.mkdir(parents=True, exist_ok=True)
        sessions, traces = training_runs(setup)
        session_copies = pause_copies(sessions, bank, 20261115)
        trace_copies = pause_copies(traces, bank, 20261116)
        base_pre, base_fine = base_paths(setup)
        report[setup] = {"training_sessions": [r.run_id for r in sessions],
                         "pauses": sum(c.meta["pauses"] for c in session_copies),
                         "pause_minutes": round(sum(c.meta["pause_s"] for c in session_copies) / 60, 1),
                         "after_exhale": sum(c.meta["pauses_after_exhale"] for c in session_copies)}
        for kind, copies, base in (("pretrain", trace_copies, base_pre), ("finetune", session_copies, base_fine)):
            addition = out / f"addition_{kind}.npz"
            export_dataset(copies, addition, window_s=60.0, stride_s=10.0, warmup_s=20.0,
                           splits={c.run_id: "train" for c in copies},
                           description="artificial short pauses spliced into training radar + belt runs (tools/pause_experiment.py)")
            merged = builder.merge_window_datasets(base, addition, out / f"dataset_{kind}_v1.npz")
            report[setup][kind] = merged
        print(f"{setup}: {report[setup]['pauses']} pauses ({report[setup]['pause_minutes']} min) in the fine-tuning copies; "
              f"pretrain {report[setup]['pretrain']['windows']}, finetune {report[setup]['finetune']['windows']}", flush=True)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "build_summary.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def preview(path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bank = noise_bank()
    sessions, _ = training_runs("main")
    colours = {EXHALE: "#9fd6a4", INHALE: "#9cbcf0", HOLD: "#f5c27a"}
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5))
    for ax, run in zip(axes, sessions[:3]):
        copy = with_pauses(run, bank, np.random.default_rng(1), 0)
        stop = int(90 * copy.fs)
        t = np.arange(stop) / copy.fs
        ax.plot(t, copy.features[0][:stop], color="black", lw=0.8)
        for start, end, label in label_runs(copy.labels[:stop]):
            if label in colours:
                ax.axvspan(start / copy.fs, end / copy.fs, color=colours[label], alpha=0.5, lw=0)
        ax.set_title(f"{copy.run_id}: {copy.meta['pauses']} pauses, {copy.meta['pause_s']} s in the whole copy", fontsize=8, loc="left")
    axes[-1].set_xlabel("time [s] (first 90 s)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(path)


# ------------------------------------------------------------------ train


def setup_obj(setup: str):
    from compare_breath_phase_training import Setup

    return Setup(DATA / setup / "dataset_pretrain_v1.npz", DATA / setup / "dataset_finetune_v1.npz", RUNS / setup)


def train(setups: list[str], seeds: tuple[int, ...] = SEEDS) -> None:
    """Two slots: the first always runs, the second takes a job only while the machine is free."""

    from compare_breath_phase_training import run_dir, run_job
    from machine_load import machine_busy

    jobs = [(setup, seed) for seed in seeds for setup in setups
            if not (run_dir("pretrain", MODEL, seed, setup_obj(setup)) / "model.pt").exists()]
    lock = threading.Lock()
    queue_lock = threading.Lock()
    active = [0]
    failures: list[str] = []

    def take() -> tuple[str, int] | None:
        with queue_lock:
            return jobs.pop(0) if jobs else None

    def slot(always: bool) -> None:
        while True:
            if not always:
                while machine_busy(own=active[0]) and jobs:
                    time.sleep(60)
            job = take()
            if job is None:
                return
            setup, seed = job
            active[0] += 1
            try:
                folder = setup_obj(setup)
                folder.out_dir.mkdir(parents=True, exist_ok=True)
                run_job("pre", MODEL, seed, 1, lock, folder)
                run_job("pretrain", MODEL, seed, 1, lock, folder)
            except RuntimeError as error:
                failures.append(str(error))
                print(error, flush=True)
            finally:
                active[0] -= 1

    threads = [threading.Thread(target=slot, args=(k == 0,)) for k in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failures:
        raise SystemExit(f"{len(failures)} run(s) failed")


# ------------------------------------------------------------------ score


def score_all() -> dict[str, Any]:
    import crossval_breath_phase_training as cv
    from compare_breath_phase_training import FINETUNE, group_scores, run_dir
    from train_breath_phase_model import load_windows

    result: dict[str, Any] = {"decision_rule": f"replace the chosen network only if mean validation macro-F1 (live) over the folds > {CHOSEN_VALIDATION}"}

    # cross-validation: the held-out session of each fold, pooled over folds per seed
    validation, pooled = [], {"online": {}, "viterbi": {}}
    per_fold = {}
    for fold in SETUPS[1:]:
        data = load_windows(setup_obj(fold).finetune)
        index = cv.held_out(data, fold)
        y, start, run = data.y[index], data.start_s[index], data.run_id[index]
        per_fold[fold] = {}
        for seed in SEEDS:
            folder = run_dir("pretrain", MODEL, seed, setup_obj(fold))
            if not (folder / "model.pt").exists():
                continue
            validation.append(cv.val_macro_f1(folder, data))
            paths = cv.model_paths(folder, data, index)
            for decoding in ("online", "viterbi"):
                pooled[decoding].setdefault(seed, []).append((y, paths[decoding], start, run))
                per_fold[fold].setdefault(decoding, []).append(cv.score(y, paths[decoding], start, run, data.fs)["accuracy"])
    overall = {}
    for decoding, by_seed in pooled.items():
        rows = [cv.score(*(np.concatenate([p[k] for p in parts]) for k in range(4)), 20.0)
                for parts in by_seed.values() if len(parts) == len(SETUPS) - 1]
        if rows:
            overall[decoding] = {key: float(np.mean([r[key] for r in rows])) for key in ("accuracy", "macro_f1", "f1_hold", "false_per_min")}
            overall[decoding]["holds_found_per_seed"] = [r["holds_found"] for r in rows]
            overall[decoding]["holds"] = rows[0]["holds"]
    result["crossval"] = {"validation_macro_f1": float(np.mean(validation)) if validation else None,
                          "validation_runs": len(validation), "overall": overall,
                          "per_fold_accuracy": {f: {d: float(np.mean(v)) for d, v in by.items()} for f, by in per_fold.items()}}
    previous = json.loads((ROOT / "runs/breath_phase/crossval_v1/summary.json").read_text())
    result["crossval_chosen"] = {d: {k: previous["overall"]["pretrain"][d][k] for k in ("accuracy", "macro_f1", "f1_hold", "false_per_min")}
                                 for d in ("online", "viterbi")}
    v = result["crossval"]["validation_macro_f1"]
    result["replaces_chosen"] = bool(v is not None and v > CHOSEN_VALIDATION)

    # fixed split: coach and belt parts of the test split (live smoother)
    data = load_windows(FINETUNE)
    parts = [group_scores(run_dir("pretrain", MODEL, s, setup_obj("main")), data) for s in SEEDS
             if (run_dir("pretrain", MODEL, s, setup_obj("main")) / "model.pt").exists()]
    if parts:
        result["test_parts"] = {part: {key: float(np.mean([p[part][key] for p in parts])) for key in ("accuracy", "f1_hold")}
                                for part in ("coach", "belt")}
        result["test_parts"]["belt"]["holds_found_per_seed"] = [p["belt"]["holds_found"] for p in parts]
    chosen_parts = json.loads((ROOT / "runs/breath_phase/compare_v1/confusion_parts.json").read_text())["network"]
    result["test_parts_chosen"] = {part: {k: chosen_parts[part][k] for k in ("accuracy", "f1_hold")} for part in ("coach", "belt")}

    # external sets with the three main-split models
    models = [run_dir("pretrain", MODEL, s, setup_obj("main")) / "model.pt" for s in SEEDS]
    if all(m.exists() for m in models):
        import breath_external_test as ext

        ext.MODELS = models
        ext.OUT = RUNS / "external"
        argv, sys.argv = sys.argv, [sys.argv[0]]
        try:
            ext.main()
        finally:
            sys.argv = argv
        mine = json.loads((ext.OUT / "summary.json").read_text())
        before = json.loads((ROOT / "runs/breath_external/summary.json").read_text())
        result["external"] = {}
        for dataset in ("schellenberger", "shi"):
            new, old = mine[dataset]["scenarios"]["all"], before[dataset]["scenarios"]["all"]
            result["external"][dataset] = {
                "pauses": {k: new["network"][k] for k in ("accuracy", "macro_f1", "holds", "holds_found")} | {"f1_hold": new["network"]["f1"]["hold"]},
                "chosen": {k: old["network"][k] for k in ("accuracy", "macro_f1", "holds", "holds_found")} | {"f1_hold": old["network"]["f1"]["hold"]},
                "detector_offline": {k: old["detector_offline"][k] for k in ("accuracy", "holds_found")} | {"f1_hold": old["detector_offline"]["f1"]["hold"]},
            }

    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "summary.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    (RUNS / "summary.md").write_text(markdown(result), encoding="utf-8")
    print(markdown(result))
    return result


def markdown(r: dict[str, Any]) -> str:
    def pct(x):
        return "-" if x is None else f"{100 * x:.1f}"

    lines = ["### Artificial short pauses (pause variant) vs the chosen network (pretrain), TCN, 3 seeds\n",
             f"Decision rule: {r['decision_rule']}.",
             f"Pause variant validation macro-F1 over the folds: **{r['crossval']['validation_macro_f1']:.3f}** "
             f"({r['crossval']['validation_runs']} runs) vs {CHOSEN_VALIDATION} -> replaces the chosen network: **{r['replaces_chosen']}**\n",
             "| test | model | accuracy % | macro-F1 | F1 hold | false /min |", "|---|---|---|---|---|---|"]
    for decoding, name in (("online", "cross-validation, live"), ("viterbi", "cross-validation, whole window")):
        new, old = r["crossval"]["overall"].get(decoding), r["crossval_chosen"][decoding]
        if new:
            lines.append(f"| {name} | pauses | {pct(new['accuracy'])} | {new['macro_f1']:.3f} | {new['f1_hold']:.2f} | {new['false_per_min']:.1f} |")
        lines.append(f"| {name} | chosen | {pct(old['accuracy'])} | {old['macro_f1']:.3f} | {old['f1_hold']:.2f} | {old['false_per_min']:.1f} |")
    if "test_parts" in r:
        lines += ["", "| fixed test split, live | model | accuracy % | F1 hold |", "|---|---|---|---|"]
        for part in ("coach", "belt"):
            for name, source in (("pauses", r["test_parts"]), ("chosen", r["test_parts_chosen"])):
                lines.append(f"| {part} | {name} | {pct(source[part]['accuracy'])} | {source[part]['f1_hold']:.2f} |")
    if "external" in r:
        lines += ["", "| external (whole recording) | model | accuracy % | F1 hold | holds >= 5 s found |", "|---|---|---|---|---|"]
        for dataset, rows in r["external"].items():
            for name in ("pauses", "chosen", "detector_offline"):
                row = rows[name]
                found = f"{row['holds_found']} of {rows['chosen']['holds']}"
                lines.append(f"| {dataset} | {name} | {pct(row['accuracy'])} | {row['f1_hold']:.2f} | {found} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("preview", "build", "train", "score", "all"))
    parser.add_argument("--setups", default=",".join(SETUPS))
    parser.add_argument("--out", type=Path, default=RUNS / "preview.png")
    args = parser.parse_args()
    setups = args.setups.split(",")
    if args.step == "preview":
        RUNS.mkdir(parents=True, exist_ok=True)
        preview(args.out)
    if args.step in ("build", "all"):
        build(setups)
    if args.step in ("train", "all"):
        train(setups)
    if args.step in ("score", "all"):
        score_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
