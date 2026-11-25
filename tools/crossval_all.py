#!/usr/bin/env python
"""Three comparisons moved into the leave-one-session-out cross-validation of the breathing-phase network.

The main cross-validation (``tools/crossval_breath_phase_training.py``, ``runs/breath_phase/crossval_v1``) tests each
of the study participant's four radar + belt sessions once (:data:`crossval_breath_phase_training.FOLDS`), with a fixed validation
session per fold; the coach (on-command) runs keep their fixed split; 3 seeds; the variant is chosen by the mean
validation macro-F1 of the live smoother and the held-out sessions' test windows are pooled over the folds.  Three
comparisons were so far made on other setups; this runner repeats them on those folds, writing only to new folders.

``gru``  (``runs/breath_phase/crossval_gru_v1/<fold>/{pre,pretrain}_gru_s<seed>``)
    Variant A ("pretrain": belt pretraining incl. copies + synthetic A121, then A121 + copies fine-tune) with the GRU
    (2 x 64, CPU) instead of the TCN, through ``compare_breath_phase_training.run_job`` on the fold datasets of the CV
    script -- the same command line as its TCN runs apart from ``--model gru --device cpu``.  Scored exactly as the CV
    script (held-out session's dataset windows, live smoother and Viterbi; validation macro-F1 read from each run's
    ``metrics.json``).  TCN-A is read from ``crossval_v1`` (not retrained).

``c``    (``runs/breath_phase/crossval_c_v1/<fold>/{stage1,stage2}_s<seed>``)
    Variant C of ``tools/phase_target_tcn.py``: belt-pretrained TCN -> other people's radars (stage1) -> own A121
    replayed through the app's live path with the 2-sample buffered filter (stage2, external train windows mixed in
    1:1).  Hyper-parameters, windows, rehearsal draw and epoch criteria are C's (``phase_target_tcn.train_stage``);
    only the A121 split changes: stage2 trains on the fold's train sessions and picks its epoch on the fold's
    validation session (+ the coach validation runs, + the external validation people, as C did); the coach runs keep
    their fixed split, exactly as in the CV datasets (the split is read from the fold's ``dataset_finetune_v1.npz``).

    Stage1 weights.  The claim "``target_v1/stage1_external`` never saw A121" holds for real A121 radar: stage1
    trains on external people only.  But it starts from ``compare_v1/pre_tcn_s0`` -- the belt pretraining of the
    FIXED split -- whose training set holds the phone50 session's belt trace (+ its time-stretched copies) and whose
    epoch was chosen on the side50 session's belt trace; these traces are the very references the test labels come
    from.  It also saw synthetic A121.  So for the phone50 and side50 folds the shared stage1 weights are not
    clean.  Default (``--stage1 fold``): stage1 is rerun per fold and seed from that fold's own belt pretraining
    ``crossval_v1/<fold>/pre_tcn_s<seed>`` (the one variant A of that fold starts from), with C's stage1 recipe.
    ``--stage1 shared`` reuses ``target_v1/stage1_external`` for every fold and seed, as originally proposed (folders
    ``crossval_c_shared1_v1`` / ``crossval_d_shared1_v1``).

    Input.  C is trained and scored on the app-replay input (``target_v1/runs_a121``: live range choice, 2 Hz
    zero-phase filter over the last 100 + 2 future frames).  A was trained on the dataset pipeline's input.  So both A
    and C are scored on BOTH inputs: the fold's dataset windows (the CV script's input) and windows cut from the
    replayed recordings with the dataset's windowing (60 s, stride 10 s, 20 s warm-up, >= 25 % labelled), the same
    held-out session, the same scoring (``crossval_breath_phase_training.score``).  The like-for-like comparison is
    A vs C on the app input; A on its own input is given beside it.  Validation macro-F1 (live smoother) is
    recomputed for every model on the input it is scored on (val split of the fold: validation session + coach
    validation runs).

``d``    (``runs/breath_phase/crossval_d_v1/<fold>/shift_<s>_s<seed>``)
    Variant D of ``tools/phase_context_offline.py``: from C's stage1 weights, label shifts 0 / 3 / 6 / 12.7 s,
    3 seeds, epoch by mean Viterbi macro-F1 over the A121 validation windows (now the fold's) and the external
    validation people (as D did); D's data recipe otherwise unchanged.  Scored offline on the fold's held-out session
    (whole replayed recording, Viterbi, frames from the full receptive field on, the last 12.7 s left out for every
    shift), next to the offline rules (``detect_phases`` on the same replayed chest), C (stage2) and A on exactly the
    same frames (frames where the rules are undecided are dropped for every method).  The shift is chosen by the
    offline Viterbi macro-F1 on the fold's validation recordings, never by test.  Seed s of D starts from stage1 of
    seed s (fold mode); D originally used one stage1 for all seeds.

    Post-processing fixed in advance.  In the pilot, "predicted holds shorter than 2 s become the neighbouring phase"
    (``phase_context_offline.absorb_short_holds``) was added after seeing results.  Here it is fixed before the CV
    run: 2 s is the shortest hold in the belt labels (``detect_phases(min_hold_s=2.0)``, holds merged), and every
    network method (D, C, A) is reported both ways side by side -- plain Viterbi and Viterbi + absorb < 2 s, with the
    shift chosen on validation separately for each decoding; the offline rules are scored as they are.

``conv`` (``runs/breath_phase/convention_v1``; nothing trained)
    Per-boundary-type lag correction (``tools/phase_convention_shift.py``): each boundary type of the prediction
    (inhale->exhale, exhale->inhale, into hold, out of hold) gets its own constant lag, chosen on VALIDATION only
    (per fold, seed and method on the fold's validation split; external sets: person-level 2-fold split inside each
    set, plus A121-validation lags applied unchanged), next to strict, the +-0.25 s guard and the global lag chosen
    on test (optimistic, as ``tools/phase_tolerance_sensitivity.py``).  Methods: A (live, Viterbi), rules (realtime,
    offline).

``--all`` runs c, d (both decodings) and conv; the GRU part is kept but runs only with ``--with-gru`` (architecture
optimisation is not the topic).  Training jobs run ``--workers`` at a time (default 4) with ``--threads`` OMP/torch
threads each (default 2; sized for a 10-core M1 Max with nothing else running -- use ``--workers 2 --threads 1`` on a
busy machine).  C and D train on the CPU (``phase_target_tcn.train_stage``), GRU on the CPU.  Every run is skipped
when its ``model.pt`` exists, so an interrupted run resumes (``conv`` has no training and is only scored).
``--summary-only`` only rescores and writes ``summary.md`` / ``summary.json`` per part and
``runs/breath_phase/crossval_all_summary.md``.  Every path is relative to the repository root (found from this
file); before training, :func:`preflight` checks that all inputs (gitignored data and earlier runs) are there.

    uv run --extra ml python tools/crossval_all.py --all
    uv run --extra ml python tools/crossval_all.py --all --with-gru
    uv run --extra ml python tools/crossval_all.py --parts c,d          # a subset
    uv run --extra ml python tools/crossval_all.py --summary-only
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np

import compare_breath_phase_training as cmp
import crossval_breath_phase_training as cv
import phase_context_offline as ctx
import phase_convention_shift as conv
import phase_target_tcn as base
from respi_net.breath_phases import IGNORE
from respi_net.nn_dataset import CHANNELS, load_run, make_windows
from train_breath_phase_model import PhaseWindows, _jsonable, load_windows

RUNS = ROOT / "runs" / "breath_phase"
TARGET = base.OUT  # runs/breath_phase/target_v1: external runs, A121 replay runs, shared stage1
SHARED_STAGE1 = TARGET / "stage1_external" / "model.pt"
PARTS = ("gru", "c", "d", "conv")
SEEDS = (0, 1, 2)
FS = base.FS
HOLD = base.HOLD
# C's and D's recipes (phase_target_tcn.cmd_stage1 / cmd_stage2, phase_context_offline.train)
STAGE1 = {"epochs": 20, "patience": 4, "lr": 3e-4}
STAGE2 = {"epochs": 20, "patience": 5, "lr": 1e-4}
SHIFT = {"epochs": ctx.EPOCHS, "patience": ctx.PATIENCE, "lr": ctx.LR}
# Viterbi + absorb: predicted holds shorter than this become the neighbouring phase.  2 s is the shortest hold in the
# belt labels (detect_phases min_hold_s=2.0, holds merged), fixed here before any CV run, not tuned on it.
MIN_HOLD_S = 2.0
assert MIN_HOLD_S == ctx.MIN_HOLD_S == base.BELT_MIN_HOLD_S
ABSORB = " + absorb <2 s"


@dataclass(frozen=True)
class Config:
    out_root: Path = RUNS
    stage1: str = "fold"  # "fold" (per fold and seed from crossval_v1/<fold>/pre_tcn_s<seed>) or "shared"
    folds: tuple[str, ...] = tuple(cv.FOLDS)
    seeds: tuple[int, ...] = SEEDS
    shifts: tuple[str, ...] = tuple(ctx.SHIFTS)
    workers: int = 4
    threads: int = 2
    epochs: int | None = None  # override every stage's epoch limit (smoke tests)
    max_windows: int | None = None  # cap training / validation windows of C and D (smoke tests)
    conv_external: bool = True  # part conv: also the external sets


def part_dir(cfg: Config, part: str) -> Path:
    name = {"gru": "crossval_gru_v1", "c": "crossval_c_v1", "d": "crossval_d_v1", "conv": "convention_v1"}[part]
    if cfg.stage1 == "shared" and part in ("c", "d"):
        name = name.replace("_v1", "_shared1_v1")
    return cfg.out_root / name


def gru_setup(cfg: Config, fold: str) -> cmp.Setup:
    return cmp.Setup(cv.DATA_CV / fold / "dataset_pretrain_v1.npz", cv.DATA_CV / fold / "dataset_finetune_v1.npz",
                     part_dir(cfg, "gru") / fold)


def tcn_a(fold: str, seed: int) -> Path:
    return cv.CV_DIR / fold / f"pretrain_tcn_s{seed}"


def gru_a(cfg: Config) -> Callable[[str, int], Path]:
    return lambda fold, seed: cmp.run_dir("pretrain", "gru", seed, gru_setup(cfg, fold))


def stage1_dir(cfg: Config, fold: str, seed: int) -> Path:
    return SHARED_STAGE1.parent if cfg.stage1 == "shared" else part_dir(cfg, "c") / fold / f"stage1_s{seed}"


def stage2_dir(cfg: Config, fold: str, seed: int) -> Path:
    return part_dir(cfg, "c") / fold / f"stage2_s{seed}"


def shift_dir(cfg: Config, fold: str, seed: int, shift: str) -> Path:
    return part_dir(cfg, "d") / fold / f"shift_{shift}_s{seed}"


def say(folder: Path, message: str, lock: threading.Lock) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    with lock:
        print(line, flush=True)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "grid.log").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


# ------------------------------------------------------------------------------------------- data


def fold_splits(fold: str) -> dict[str, str]:
    """Split of every real A121 run (radar + belt sessions and coach runs) in this fold's CV dataset."""

    old = base.FINETUNE_V1
    base.FINETUNE_V1 = cv.DATA_CV / fold / "dataset_finetune_v1.npz"
    try:
        splits = base.a121_splits()
    finally:
        base.FINETUNE_V1 = old
    test, val = cv.FOLDS[fold]
    assert splits[f"a121_belt_{test}"] == "test" and splits[f"a121_belt_{val}"] == "val", (fold, splits)
    missing = [name for name in splits if not (base.RUNS_A121 / f"{name}.npz").exists()]
    if missing:
        raise FileNotFoundError(f"no app-replay run for {missing}; run tools/phase_target_tcn.py a121")
    return splits


def replay_runs(fold: str, split: str) -> list:
    return [load_run(base.RUNS_A121 / f"{name}.npz") for name, part in sorted(fold_splits(fold).items()) if part == split]


def external_by_split() -> dict[str, list]:
    old, base.OUT = base.OUT, TARGET  # external_runs_by_split reads OUT / external_runs.csv
    try:
        return base.external_runs_by_split()
    finally:
        base.OUT = old


def _cap(X: np.ndarray, y: np.ndarray, limit: int | None, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    if limit is None or len(X) <= limit:
        return X, y
    pick = np.sort(np.random.default_rng(seed).choice(len(X), size=limit, replace=False))
    return X[pick], y[pick]


# ------------------------------------------------------------------------------------- training


def train_one(cfg: Config, job: str, fold: str, seed: int, shift: str | None) -> None:
    """One C stage or D shift in this process (called through the ``_train`` subcommand)."""

    import torch
    from respi_net.phase_model import load_checkpoint

    torch.set_num_threads(cfg.threads)
    ext = external_by_split()
    ext_val = [r for r in ext["val"] if r.meta.get("dataset") != "mmwave110"]
    cap = cfg.max_windows
    if job == "stage1":  # phase_target_tcn.cmd_stage1, init = this fold's belt pretraining
        X, y, _ = base.windows(ext["train"], stride_s=10.0)
        Xv, yv, _ = base.windows(ext_val, stride_s=20.0)
        X, y = _cap(X, y, cap)
        base.OUT = part_dir(cfg, "c") / fold
        init = cv.CV_DIR / fold / f"pre_tcn_s{seed}" / "model.pt"
        hp = {**STAGE1, "epochs": cfg.epochs or STAGE1["epochs"]}
        base.train_stage(f"stage1_s{seed}", init, X, y, {"external_val": _cap(Xv, yv, cap)}, seed=seed, **hp)
        return
    a_train, a_val = replay_runs(fold, "train"), replay_runs(fold, "val")
    Xa, ya, _ = base.windows(a_train, stride_s=5.0)
    Xav, yav, _ = base.windows(a_val, stride_s=5.0)
    Xe, ye, _ = base.windows(ext["train"], stride_s=10.0)
    Xev, yev, _ = base.windows(ext_val, stride_s=20.0)
    pick = np.random.default_rng(7).choice(len(Xe), size=min(len(Xe), len(Xa)), replace=False)  # rehearsal 1:1, as C/D
    X_tr, y_tr = _cap(np.concatenate([Xa, Xe[pick]]), np.concatenate([ya, ye[pick]]), cap)
    Xav, yav = _cap(Xav, yav, cap)
    Xev, yev = _cap(Xev, yev, cap)
    init = stage1_dir(cfg, fold, seed) / "model.pt"
    print(f"{fold} {job} s{seed}: A121 train {len(Xa)} windows ({len(a_train)} runs) + external {len(pick)}; "
          f"A121 val {len(Xav)} ({', '.join(r.run_id for r in a_val)}); init {init}", flush=True)
    if job == "stage2":  # phase_target_tcn.cmd_stage2
        base.OUT = part_dir(cfg, "c") / fold
        hp = {**STAGE2, "epochs": cfg.epochs or STAGE2["epochs"]}
        base.train_stage(f"stage2_s{seed}", init, X_tr, y_tr, {"a121_val": (Xav, yav), "external_val": (Xev, yev)},
                         seed=seed, **hp)
        return
    # phase_context_offline.train: shifted labels, epoch by Viterbi macro-F1
    d = ctx.SHIFTS[shift]
    ctx.SWITCH_PROB = load_checkpoint(init)[1]["decoding"]["switch_prob"]
    base.live_macro_f1 = ctx.viterbi_macro_f1
    base.OUT = part_dir(cfg, "d") / fold
    hp = {**SHIFT, "epochs": cfg.epochs or SHIFT["epochs"]}
    base.train_stage(f"shift_{shift}_s{seed}", init, X_tr, ctx.shifted(y_tr, d),
                     {"a121_val": (Xav, ctx.shifted(yav, d)), "external_val": (Xev, ctx.shifted(yev, d))}, seed=seed, **hp)


def config_args(cfg: Config) -> list[str]:
    out = ["--out-root", str(cfg.out_root), "--stage1", cfg.stage1, "--threads", str(cfg.threads)]
    if cfg.epochs:
        out += ["--epochs", str(cfg.epochs)]
    if cfg.max_windows:
        out += ["--max-windows", str(cfg.max_windows)]
    return out


def spawn(cfg: Config, part: str, job: str, fold: str, seed: int, shift: str | None, target: Path, lock: threading.Lock) -> None:
    if (target / "model.pt").exists():
        return
    folder = part_dir(cfg, part)
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(Path(__file__).resolve()), "_train", job, fold, str(seed), *(["--shift", shift] if shift else []),
               *config_args(cfg)]
    env = {**os.environ, "OMP_NUM_THREADS": str(cfg.threads), "MKL_NUM_THREADS": str(cfg.threads), "PYTHONUNBUFFERED": "1"}
    label = f"{fold}/{target.name}"
    started = time.perf_counter()
    say(folder, f"start {label}", lock)
    log = target.parent / f"{target.name}.log"
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    status = "done" if result.returncode == 0 else f"FAILED ({result.returncode}), see {log}"
    say(folder, f"{status} {label} in {(time.perf_counter() - started) / 60:.1f} min", lock)
    if result.returncode:
        raise RuntimeError(f"{label} failed; see {log}")


def _finish(futures: list, what: str) -> None:
    failures = [f.exception() for f in futures if f.exception()]
    for error in failures:
        print(error, flush=True)
    if failures:
        raise SystemExit(f"{what}: {len(failures)} job(s) failed")


def train_gru(cfg: Config) -> None:
    for fold in cfg.folds:
        cv.build_fold(fold)  # no-op: the CV script's fold datasets exist
    if cfg.epochs:
        cmp.COMMON = [*cmp.COMMON, "--epochs", str(cfg.epochs)]  # smoke tests only; in this process
    lock = threading.Lock()
    folder = part_dir(cfg, "gru")
    with ThreadPoolExecutor(cfg.workers) as pool:
        futures = []
        for seed in cfg.seeds:
            for fold in cfg.folds:
                setup = gru_setup(cfg, fold)
                setup.out_dir.mkdir(parents=True, exist_ok=True)
                futures.append(pool.submit(lambda s=setup, k=seed: (cmp.run_job("pre", "gru", k, cfg.threads, lock, s),
                                                                    cmp.run_job("pretrain", "gru", k, cfg.threads, lock, s))))
        _finish(futures, "gru")
    say(folder, "gru: all runs present", lock)


class Stage1Gate:
    """Each fold/seed stage1 is trained once even when several jobs need it at the same time."""

    def __init__(self, cfg: Config, lock: threading.Lock):
        self.cfg, self.lock, self.locks = cfg, lock, {}
        self.guard = threading.Lock()

    def ensure(self, fold: str, seed: int) -> None:
        if self.cfg.stage1 == "shared":
            if not SHARED_STAGE1.exists():
                raise FileNotFoundError(SHARED_STAGE1)
            return
        with self.guard:
            key_lock = self.locks.setdefault((fold, seed), threading.Lock())
        with key_lock:
            init = cv.CV_DIR / fold / f"pre_tcn_s{seed}" / "model.pt"
            if not init.exists():
                raise FileNotFoundError(f"{init}: run tools/crossval_breath_phase_training.py first")
            spawn(self.cfg, "c", "stage1", fold, seed, None, stage1_dir(self.cfg, fold, seed), self.lock)


def train_c(cfg: Config) -> None:
    lock = threading.Lock()
    gate = Stage1Gate(cfg, lock)
    with ThreadPoolExecutor(cfg.workers) as pool:
        futures = [pool.submit(lambda f=fold, k=seed: (gate.ensure(f, k),
                                                       spawn(cfg, "c", "stage2", f, k, None, stage2_dir(cfg, f, k), lock)))
                   for seed in cfg.seeds for fold in cfg.folds]
        _finish(futures, "c")
    say(part_dir(cfg, "c"), "c: all runs present", lock)


def train_d(cfg: Config) -> None:
    lock = threading.Lock()
    gate = Stage1Gate(cfg, lock)
    with ThreadPoolExecutor(cfg.workers) as pool:
        futures = [pool.submit(lambda f=fold, k=seed, n=shift: (gate.ensure(f, k),
                                                                spawn(cfg, "d", "shift", f, k, n, shift_dir(cfg, f, k, n), lock)))
                   for seed in cfg.seeds for fold in cfg.folds for shift in cfg.shifts]
        _finish(futures, "d")
    say(part_dir(cfg, "d"), "d: all runs present", lock)


# -------------------------------------------------------------------- window scoring (as the CV script)


_WINDOWS: dict[tuple[str, str], PhaseWindows] = {}


def windows_for(fold: str, kind: str) -> PhaseWindows:
    """``dataset``: the fold's dataset_finetune_v1 windows (the CV script's input).  ``app``: the replayed recordings
    of the fold's val and test runs cut with the dataset's windowing (val + test splits only)."""

    key = (fold, kind)
    if key in _WINDOWS:
        return _WINDOWS[key]
    path = cv.DATA_CV / fold / "dataset_finetune_v1.npz"
    if kind == "dataset":
        data = load_windows(path)
    else:
        meta = load_windows(path).meta
        splits = fold_splits(fold)
        runs = [load_run(base.RUNS_A121 / f"{n}.npz") for n in sorted(splits) if splits[n] in ("val", "test")]
        runs = [replace(r, fs=FS) if abs(r.fs - FS) / FS < 0.01 else r for r in runs]  # as phase_target_tcn.windows
        w = make_windows(runs, window_s=meta["window_s"], stride_s=meta["stride_s"], warmup_s=meta["warmup_s"])
        data = PhaseWindows(w["X"].astype(np.float32), w["y"].astype(np.int64), np.array([splits[r] for r in w["run_id"]]),
                            w["run_id"].astype(str), w["start_s"].astype(float), {"fs": FS, "channels": list(CHANNELS)})
    _WINDOWS[key] = data
    return data


@dataclass
class Entry:
    """One row of a window-scored comparison: which model folder per (fold, seed), on which input, and where its
    validation macro-F1 comes from (``metrics``: the run's metrics.json as the CV script; ``recompute``)."""

    folder: Callable[[str, int], Path]
    kind: str
    val: str = "recompute"


def score_windows(entries: dict[str, Entry], folds: tuple[str, ...], seeds: tuple[int, ...]) -> dict[str, Any]:
    from respi_net.phase_metrics import guard_boundaries, score_phases

    per_fold: dict[str, Any] = {}
    pooled: dict[str, dict[str, dict[int, list]]] = {}
    validation: dict[str, dict[int, list[float]]] = {name: {} for name in entries}
    kinds = sorted({e.kind for e in entries.values()})
    for fold in folds:
        per_fold[fold] = {}
        sources: dict[str, tuple[str, dict[int, dict[str, np.ndarray]]]] = {}
        for kind in kinds:
            data = windows_for(fold, kind)
            sources[f"detector ({kind} input)"] = (kind, {0: cv.detector_paths(data, cv.held_out(data, fold))})
        for name, entry in entries.items():
            data = windows_for(fold, entry.kind)
            index, val_index = cv.held_out(data, fold), data.indices("val")
            by_seed = {}
            for seed in seeds:
                folder = entry.folder(fold, seed)
                if not (folder / "model.pt").exists():
                    continue
                by_seed[seed] = cv.model_paths(folder, data, index)
                # validation macro-F1 (live) with the default tolerance, recomputed for every entry
                online = cv.model_paths(folder, data, val_index)["online"]
                value = score_phases(guard_boundaries(data.y[val_index], data.fs).ravel(), online.ravel()).macro_f1
                validation[name].setdefault(seed, []).append(value)
            sources[name] = (entry.kind, by_seed)
        for name, (kind, by_seed) in sources.items():
            if not by_seed:
                continue
            data = windows_for(fold, kind)
            index = cv.held_out(data, fold)
            y, start, run = data.y[index], data.start_s[index], data.run_id[index]
            per_fold[fold][name] = {}
            for decoding in ("online", "viterbi"):
                rows = [cv.score(y, paths[decoding], start, run, data.fs) for paths in by_seed.values()]
                per_fold[fold][name][decoding] = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
                for seed, paths in by_seed.items():
                    pooled.setdefault(name, {}).setdefault(decoding, {}).setdefault(seed, []).append((y, paths[decoding], start, run))
        print(f"  fold {fold} scored", flush=True)
    overall: dict[str, Any] = {}
    for name, decodings in pooled.items():
        overall[name] = {}
        for decoding, by_seed in decodings.items():
            complete = {s: parts for s, parts in by_seed.items() if len(parts) == len(folds)}
            rows = {s: cv.score(*(np.concatenate([p[k] for p in parts]) for k in range(4)), FS) for s, parts in complete.items()}
            if not rows:
                continue
            keys = list(next(iter(rows.values())))
            overall[name][decoding] = {
                **{key: cmp._mean_std([r[key] for r in rows.values()])[0] for key in keys},
                **{f"{key}_std": cmp._mean_std([r[key] for r in rows.values()])[1] for key in keys},
                "per_seed": {s: {k: r[k] for k in ("accuracy", "macro_f1", "f1_hold", "holds_found")} for s, r in rows.items()},
                "seeds": len(rows),
            }
    return {"overall": overall, "per_fold": per_fold, "validation_macro_f1": _validation(validation, folds),
            "inputs": {name: e.kind for name, e in entries.items()}}


def _validation(validation: dict[str, dict[int, list[float]]], folds: tuple[str, ...]) -> dict[str, Any]:
    out = {}
    for name, by_seed in validation.items():
        complete = {s: v for s, v in by_seed.items() if len(v) == len(folds)}
        if complete:
            seed_means = [float(np.mean(v)) for v in complete.values()]
            out[name] = {"mean": float(np.mean(seed_means)), "seed_std": float(np.std(seed_means)),
                         "per_seed_mean_over_folds": dict(zip(complete, seed_means)),
                         "per_fold_mean_over_seeds": {f: float(np.mean([v[i] for v in complete.values()])) for i, f in enumerate(folds)}}
    return out


# ------------------------------------------------------------------- offline scoring (as variant D)


def offline_paths(model_dir: Path, run, d: int, end: int) -> np.ndarray:
    from respi_net.phase_metrics import transition_log_matrix, viterbi_decode
    from respi_net.phase_model import load_checkpoint

    model, info = load_checkpoint(model_dir / "model.pt")
    lp = ctx.log_probs(model, run, d, end)
    return viterbi_decode(lp, transition_log_matrix(math.log(info["decoding"]["switch_prob"])))


def offline_rows(cfg: Config, fold: str, split: str, methods: dict[str, tuple[Callable[[str, int], Path], int, str]],
                 seeds: tuple[int, ...]) -> dict[str, dict[int, list]]:
    """(y, path) per recording on the frames every method is scored on; methods name -> (folder, shift frames, input)."""

    from respi_net.phase_baseline import detect_phases

    out: dict[str, dict[int, list]] = {}
    names = [name for name, part in sorted(fold_splits(fold).items()) if part == split]
    if split == "test":
        names = [n for n in names if cv.FOLDS[fold][0] in n]  # the held-out session only, as the CV script
    for name in names:
        run = load_run(base.RUNS_A121 / f"{name}.npz")
        if abs(run.fs - FS) / FS < 0.01:
            run = replace(run, fs=FS)
        native = None
        end = len(run.labels) - ctx.MAX_SHIFT
        if end <= ctx.RF:
            continue
        rules = detect_phases(run.features[0], run.fs, causal=False)[:end]
        y = run.labels[:end].astype(np.int64).copy()
        keep = (np.arange(end) >= ctx.RF) & (y != IGNORE) & (rules != IGNORE)
        y[~keep] = IGNORE
        out.setdefault("rules (offline)", {}).setdefault(0, []).append((y, rules))
        for method, (where, d, kind) in methods.items():
            if kind == "dataset" and native is None:
                native = base.original_run(name)
            for seed in seeds:
                folder = where(fold, seed)
                if (folder / "model.pt").exists():
                    path = offline_paths(folder, native if kind == "dataset" else run, d, end)
                    out.setdefault(method, {}).setdefault(seed, []).append((y, path))
                    out.setdefault(f"{method}{ABSORB}", {}).setdefault(seed, []).append((y, ctx.absorb_short_holds(path, FS, MIN_HOLD_S)))
    return out


def offline_metrics(rows: list) -> dict[str, Any]:
    from respi_net.phase_metrics import guard_boundaries, score_phases

    y = np.concatenate([guard_boundaries(a, FS) for a, _ in rows])  # default tolerance, per recording
    p = np.concatenate([b for _, b in rows])
    keep = y != IGNORE
    s = score_phases(y[keep], p[keep])
    base.MIN_FALSE_HOLD_S = ctx.MIN_HOLD_S
    events = [base.hold_events(a, b, FS) for a, b in rows]
    return {"frames": int(keep.sum()), "accuracy": s.accuracy, "macro_f1": s.macro_f1,
            "f1_hold": s.per_class["hold"]["f1"] if s.per_class["hold"]["support"] else float("nan"),
            "reference_holds": sum(e["reference_holds"] for e in events), "holds_found": sum(e["found"] for e in events),
            "false_holds": sum(e["false_holds"] for e in events)}


def score_offline(cfg: Config) -> dict[str, Any]:
    methods: dict[str, tuple[Callable[[str, int], Path], int, str]] = {
        f"D shift {n}": ((lambda f, k, n=n: shift_dir(cfg, f, k, n)), ctx.SHIFTS[n], "app") for n in cfg.shifts}
    methods["C (stage2, app input)"] = ((lambda f, k: stage2_dir(cfg, f, k)), 0, "app")
    methods["A (TCN, app input)"] = (tcn_a, 0, "app")
    methods["A (TCN, own input)"] = (tcn_a, 0, "dataset")
    result: dict[str, Any] = {}
    for split in ("val", "test"):
        gathered: dict[str, dict[int, list]] = {}
        for fold in cfg.folds:
            for method, by_seed in offline_rows(cfg, fold, split, methods, cfg.seeds).items():
                for seed, rows in by_seed.items():
                    gathered.setdefault(method, {}).setdefault(seed, []).append(rows)
            print(f"  offline {split} fold {fold} scored", flush=True)
        block = {}
        for method, by_seed in gathered.items():
            complete = {s: parts for s, parts in by_seed.items() if len(parts) == len(cfg.folds)}
            if not complete:
                continue
            per_seed = {s: offline_metrics([r for part in parts for r in part]) for s, parts in complete.items()}
            keys = [k for k in next(iter(per_seed.values())) if k != "frames"]
            block[method] = {**{k: cmp._mean_std([m[k] for m in per_seed.values()])[0] for k in keys},
                             **{f"{k}_std": cmp._mean_std([m[k] for m in per_seed.values()])[1] for k in keys},
                             "frames": next(iter(per_seed.values()))["frames"], "per_seed": per_seed, "seeds": len(per_seed)}
        result[split] = block
    for suffix, key in (("", "chosen_shift_by_validation"), (ABSORB, "chosen_shift_by_validation_absorb")):
        shifts = {m: result["val"][m]["macro_f1"] for m in result["val"]
                  if m.startswith("D shift") and m.endswith(ABSORB) == bool(suffix)}
        result[key] = max(shifts, key=shifts.get) if shifts else None
    result["min_hold_s"] = MIN_HOLD_S
    return result


# ------------------------------------------------------------------------------------- summaries


def _pm(row: dict | None, key: str, scale: float = 1.0, digits: int = 3) -> str:
    if not row or not isinstance(row.get(key), (int, float)) or not math.isfinite(row[key]):
        return "-"
    std = row.get(f"{key}_std")
    if isinstance(std, (int, float)) and math.isfinite(std) and row.get("seeds", 1) > 1:
        return f"{scale * row[key]:.{digits}f} ± {scale * std:.{digits}f}"
    return f"{scale * row[key]:.{digits}f}"


def _val_cell(val: dict | None) -> str:
    return "-" if not val else f"{val['mean']:.3f} ± {val['seed_std']:.3f}"


def window_table(summary: dict[str, Any], names: list[str], decodings=("online", "viterbi")) -> list[str]:
    lines = ["| model | input | decoding | val macro-F1 (live) | test accuracy % | test macro-F1 | test hold F1 | boundary error s | false /min |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name in names:
        for decoding in decodings:
            row = summary["overall"].get(name, {}).get(decoding)
            if not row:
                continue
            kind = summary["inputs"].get(name, name.split("(")[-1].split(" ")[0] if "detector" in name else "-")
            val = summary["validation_macro_f1"].get(name) if decoding == "online" else None
            lines.append(f"| {name} | {kind} | {'live' if decoding == 'online' else 'Viterbi'} | {_val_cell(val)} | "
                         f"{_pm(row, 'accuracy', 100, 1)} | {_pm(row, 'macro_f1')} | {_pm(row, 'f1_hold', 1, 2)} | "
                         f"{_pm(row, 'boundary_error_s', 1, 2)} | {_pm(row, 'false_per_min', 1, 1)} |")
    return lines


def per_fold_table(summary: dict[str, Any], names: list[str]) -> list[str]:
    lines = ["| held-out session | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for fold, rows in summary["per_fold"].items():
        lines.append(f"| {fold} | " + " | ".join(f"{100 * rows[n]['online']['accuracy']:.1f}" if n in rows else "-" for n in names) + " |")
    return lines


def summarise_gru(cfg: Config) -> tuple[dict[str, Any], str]:
    entries = {"TCN-A": Entry(tcn_a, "dataset", "metrics"), "GRU-A": Entry(gru_a(cfg), "dataset", "metrics")}
    summary = score_windows(entries, cfg.folds, cfg.seeds)
    names = ["TCN-A", "GRU-A", "detector (dataset input)"]
    md = ["## TCN-A vs GRU-A, leave-one-session-out (held-out sessions pooled; mean ± std over seeds)\n",
          "Dataset windows of each fold (the CV script's input and scoring); validation macro-F1 of the live smoother "
          "from each run's metrics.json (the selection criterion of the CV script).\n",
          *window_table(summary, names), "", "Per held-out session, live accuracy % (mean over seeds):\n", *per_fold_table(summary, names)]
    return summary, "\n".join(md) + "\n"


def summarise_c(cfg: Config) -> tuple[dict[str, Any], str]:
    c2 = lambda f, k: stage2_dir(cfg, f, k)  # noqa: E731
    c1 = lambda f, k: stage1_dir(cfg, f, k)  # noqa: E731
    entries = {"A (TCN)": Entry(tcn_a, "app"), "C": Entry(c2, "app"), "C stage1 (no A121)": Entry(c1, "app"),
               "A (TCN), own input": Entry(tcn_a, "dataset", "metrics"), "C on dataset input": Entry(c2, "dataset")}
    summary = score_windows(entries, cfg.folds, cfg.seeds)
    summary["stage1"] = cfg.stage1
    names = ["A (TCN)", "C", "C stage1 (no A121)", "detector (app input)", "A (TCN), own input", "C on dataset input", "detector (dataset input)"]
    md = ["## Variant A vs variant C, leave-one-session-out (held-out sessions pooled; mean ± std over seeds)\n",
          f"C stage1: {'per fold and seed from crossval_v1/<fold>/pre_tcn_s<seed>' if cfg.stage1 == 'fold' else 'shared target_v1/stage1_external'}. "
          "app = windows of the app-replay recordings (C's input), dataset = the CV datasets' windows (A's input); same "
          "windowing and scoring.  Validation macro-F1 is recomputed on the input in that row (A on its own input: "
          "metrics.json).\n",
          *window_table(summary, names), "", "Per held-out session, live accuracy % (mean over seeds):\n", *per_fold_table(summary, names)]
    return summary, "\n".join(md) + "\n"


def summarise_d(cfg: Config) -> tuple[dict[str, Any], str]:
    summary = score_offline(cfg)
    summary["stage1"] = cfg.stage1
    md = ["## Variant D (label shift, offline) in leave-one-session-out (held-out sessions pooled; mean ± std over seeds)\n",
          f"Whole replayed recordings, Viterbi; frames from {ctx.RF / FS:.2f} s to the end minus {ctx.MAX_SHIFT / FS:.1f} s, "
          "and only where the rules decided, identical for every method.  Validation: the same scoring on the fold's "
          f"validation recordings (session + coach runs).  Every network is decoded twice: plain Viterbi, and Viterbi with "
          f"predicted holds shorter than {MIN_HOLD_S:g} s absorbed into the neighbouring phase ('{ABSORB.strip()}'; {MIN_HOLD_S:g} s = "
          "the shortest hold in the belt labels, fixed before the CV run); the rules are scored as they are.  Shift chosen by "
          f"validation: **{summary['chosen_shift_by_validation']}** (plain), **{summary['chosen_shift_by_validation_absorb']}** (absorb).\n",
          "| method | val macro-F1 (Viterbi) | test accuracy % | test macro-F1 | test hold F1 | holds found | false holds >= 2 s |",
          "|---|---|---|---|---|---|---|"]
    for method, row in summary["test"].items():
        val = summary["val"].get(method)
        md.append(f"| {method} | {_pm(val, 'macro_f1')} | {_pm(row, 'accuracy', 100, 1)} | {_pm(row, 'macro_f1')} | "
                  f"{_pm(row, 'f1_hold', 1, 2)} | {_pm(row, 'holds_found', 1, 1)} of {row['reference_holds']:.0f} | {_pm(row, 'false_holds', 1, 1)} |")
    return summary, "\n".join(md) + "\n"


def summarise_conv(cfg: Config) -> tuple[dict[str, Any], str]:
    result = conv.run(cfg.folds, cfg.seeds, part_dir(cfg, "conv"), cfg.conv_external)
    return conv._plain(result), conv.markdown(result)


def conv_table(result: dict[str, Any]) -> list[str]:
    head = ["", "### Boundary convention (accuracy %, mean ± std over seeds; macro-F1 / hold F1 in summary.md of convention_v1)\n",
            "| set | method | strict | global shift (test, optimistic) | per-type shifts (chosen on validation) | guard ±0.25 s |",
            "|---|---|---|---|---|---|"]
    rows = [("CV", name, row["scores"]) for name, row in result.get("crossval", {}).items()]
    for dataset, block in result.get("external", {}).items():
        rows += [(f"{dataset} (person split)", method, row["scores"]) for method, row in block.items() if isinstance(row, dict)]
    return head + [f"| {where} | {name} | " + " | ".join(conv._cell(scores.get(c)) for c in ("strict", "global_test", "per_type_val", "guard")) + " |"
                   for where, name, scores in rows]


def combined(cfg: Config, parts: dict[str, dict[str, Any]]) -> str:
    lines = [f"# Cross-validation of the extra comparisons ({len(cfg.folds)} folds: {', '.join(cfg.folds)}; seeds {', '.join(map(str, cfg.seeds))})\n",
             "Validation macro-F1 is the selection criterion (mean over folds, ± std over seeds); test = held-out "
             "sessions pooled over folds, mean ± std over seeds.  Details in each part's summary.md.\n",
             "| comparison | model | input | decoding | val macro-F1 | test accuracy % | test macro-F1 | test hold F1 |",
             "|---|---|---|---|---|---|---|---|"]

    def window_rows(label: str, summary: dict, names: list[str]) -> None:
        for name in names:
            row = summary["overall"].get(name, {}).get("online")
            if row:
                lines.append(f"| {label} | {name} | {summary['inputs'].get(name, '-')} | live | {_val_cell(summary['validation_macro_f1'].get(name))} | "
                             f"{_pm(row, 'accuracy', 100, 1)} | {_pm(row, 'macro_f1')} | {_pm(row, 'f1_hold', 1, 2)} |")

    if "gru" in parts:
        window_rows("(a) TCN vs GRU", parts["gru"], ["TCN-A", "GRU-A"])
    if "c" in parts:
        window_rows("(b) A vs C", parts["c"], ["A (TCN)", "C", "A (TCN), own input"])
    if "d" in parts:
        d = parts["d"]
        chosen = [d.get("chosen_shift_by_validation"), d.get("chosen_shift_by_validation_absorb")]
        order = [chosen[0], "C (stage2, app input)", "A (TCN, app input)", chosen[1], f"C (stage2, app input){ABSORB}",
                 f"A (TCN, app input){ABSORB}", "rules (offline)"]
        for method in order:
            row = d["test"].get(method) if method else None
            if row:
                label = (f"{method} (chosen)" if method in chosen else method).replace(ABSORB, "")
                decoding = "rules" if method.startswith("rules") else ("Viterbi" + ABSORB if method.endswith(ABSORB) else "Viterbi")
                lines.append(f"| (c) D offline | {label} | app | {decoding} | {_pm(d['val'].get(method), 'macro_f1')} | "
                             f"{_pm(row, 'accuracy', 100, 1)} | {_pm(row, 'macro_f1')} | {_pm(row, 'f1_hold', 1, 2)} |")
    if "conv" in parts:
        lines += conv_table(parts["conv"])
    return "\n".join(lines) + "\n"


def summarise(cfg: Config, parts: list[str]) -> None:
    import torch

    torch.set_num_threads(max(1, cfg.threads))
    done: dict[str, dict[str, Any]] = {}
    for part, fn in (("gru", summarise_gru), ("c", summarise_c), ("d", summarise_d), ("conv", summarise_conv)):
        if part not in parts:
            continue
        print(f"scoring {part}", flush=True)
        summary, md = fn(cfg)
        folder = part_dir(cfg, part)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2, default=float) + "\n", encoding="utf-8")
        (folder / "summary.md").write_text(md, encoding="utf-8")
        print(md)
        done[part] = summary
    for part in parts:  # the combined table: the requested parts, from their summaries
        path = part_dir(cfg, part) / "summary.json"
        if part not in done and path.exists():
            done[part] = json.loads(path.read_text())
    table = combined(cfg, done)
    (cfg.out_root / "crossval_all_summary.md").write_text(table, encoding="utf-8")
    print(table)
    print(f"wrote {cfg.out_root / 'crossval_all_summary.md'}")


# ------------------------------------------------------------------------------------------- main


def preflight(cfg: Config, parts: list[str], training: bool) -> None:
    """Every input the requested parts read (gitignored data and earlier runs), relative to the repository root."""

    need: list[Path] = []
    finetune = cv.DATA_CV
    for fold in cfg.folds:
        need += [finetune / fold / "dataset_finetune_v1.npz"]
        need += [tcn_a(fold, s) / name for s in cfg.seeds for name in ("model.pt", "metrics.json")]
        if "gru" in parts and training:
            need += [finetune / fold / "dataset_pretrain_v1.npz"]
        if ("c" in parts or "d" in parts) and training and cfg.stage1 == "fold":
            need += [cv.CV_DIR / fold / f"pre_tcn_s{s}" / "model.pt" for s in cfg.seeds]
    if {"c", "d"} & set(parts):
        need += [TARGET / "external_runs.csv", base.RUNS_EXT, base.RUNS_A121, base.A121_RUNS, base.GUIDED_RUNS]
        if cfg.stage1 == "shared":
            need.append(SHARED_STAGE1)
    if "conv" in parts and cfg.conv_external:
        need += [cmp.FINETUNE, *conv._models()]
        if not conv.EXTERNAL_CACHE.exists():
            import breath_external_test as bet
            import breath_external_vitalsense as bev

            need += [bet.SCHELL, bet.SHI, bev.DATA]
    missing = sorted({str(p.relative_to(ROOT)) for p in need if not p.exists()})
    if missing:
        raise SystemExit("missing inputs (copy them from the machine that made them):\n  " + "\n  ".join(missing))
    if {"c", "d"} & set(parts):
        for fold in cfg.folds:
            fold_splits(fold)  # every A121 run of the fold has its app replay
    print(f"preflight: inputs present for {', '.join(parts)}", flush=True)



def _list(text: str) -> tuple[str, ...]:
    return tuple(x for x in text.split(",") if x)


def add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out-root", type=Path, default=RUNS, help="parent of the part folders (default runs/breath_phase)")
    parser.add_argument("--stage1", choices=("fold", "shared"), default="fold", help="C/D stage1 weights (see the docstring)")
    parser.add_argument("--threads", type=int, default=2, help="OMP/torch threads per training process")
    parser.add_argument("--epochs", type=int, default=None, help="cap every stage's epochs (smoke tests)")
    parser.add_argument("--max-windows", type=int, default=None, help="cap C/D training and validation windows (smoke tests)")


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "_train":
        parser = argparse.ArgumentParser()
        parser.add_argument("_train")
        parser.add_argument("job", choices=("stage1", "stage2", "shift"))
        parser.add_argument("fold", choices=list(cv.FOLDS))
        parser.add_argument("seed", type=int)
        parser.add_argument("--shift", choices=list(ctx.SHIFTS), default=None)
        add_config_args(parser)
        args = parser.parse_args()
        cfg = Config(out_root=args.out_root, stage1=args.stage1, threads=args.threads, epochs=args.epochs, max_windows=args.max_windows)
        train_one(cfg, args.job, args.fold, args.seed, args.shift)
        return 0
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="train and score gru, c and d in sequence")
    parser.add_argument("--parts", default=None, help="comma-separated subset of gru,c,d,conv (train and score)")
    parser.add_argument("--summary-only", action="store_true", help="only rescore the runs there (all parts unless --parts)")
    parser.add_argument("--folds", default=",".join(cv.FOLDS))
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--shifts", default=",".join(ctx.SHIFTS), help="D's label shifts")
    parser.add_argument("--workers", type=int, default=4, help="training processes at once")
    parser.add_argument("--with-gru", action="store_true", help="--all / --summary-only: include the GRU part (a)")
    parser.add_argument("--conv-no-external", action="store_true", help="part conv: cross-validation only")
    add_config_args(parser)
    args = parser.parse_args()
    default_parts = [p for p in PARTS if p != "gru" or args.with_gru]
    parts = default_parts if args.all or (args.summary_only and not args.parts) else list(_list(args.parts or ""))
    if not parts:
        parser.error("give --all, --parts or --summary-only")
    cfg = Config(out_root=args.out_root, stage1=args.stage1, folds=_list(args.folds), seeds=tuple(int(s) for s in _list(args.seeds)),
                 shifts=_list(args.shifts), workers=args.workers, threads=args.threads, epochs=args.epochs, max_windows=args.max_windows,
                 conv_external=not args.conv_no_external)
    unknown = (set(parts) - set(PARTS)) | (set(cfg.folds) - set(cv.FOLDS)) | (set(cfg.shifts) - set(ctx.SHIFTS))
    if unknown:
        parser.error(f"unknown {sorted(unknown)}")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    preflight(cfg, parts, training=not args.summary_only)
    if not args.summary_only:
        for part in parts:
            {"gru": train_gru, "c": train_c, "d": train_d, "conv": lambda _: None}[part](cfg)
    summarise(cfg, parts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
