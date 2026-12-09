#!/usr/bin/env python
"""Confidence intervals for the main live comparison (the evaluation): network vs real-time rules, app-filter input.

The held-out windows of the four leave-one-session-out folds are rebuilt exactly as in
``tools/crossval_app_input.py --input app`` (same models, windows, labels and scoring), so the point estimates are the
research numbers.  Per window the sample counts (correct / scored), the matched boundaries with their summed absolute
error and the false phase changes are stored; every metric is a ratio of sums over windows, so a resample is scored
exactly as the full set.

Block bootstrap: windows overlap (60 s, stride 10 s), so whole blocks of consecutive windows are resampled, not single
windows.  The windows of each session, in time order, are split into consecutive blocks of near-equal size covering about
``--block-s`` of window starts each (default 120 s, at least two blocks per session), so no block is a one-window
remnant drawn as often as a full one.  Blocks are drawn with replacement within
each session (every session keeps its number of blocks), and the network and the rules are scored on the same draw
(paired).  Windows at the edge of adjacent blocks still overlap, so the intervals are approximate.  The network value is the mean of its three seeds, as in the research.
95 % percentile intervals.  The intervals describe these four sessions of one person, not other people.

Sign test over sessions (accuracy): the network beat the rules in k of the 4 sessions; one-sided p = P(X >= k),
X ~ Bin(4, 1/2); the two-sided p is also stored.

    uv run --extra ml python tools/crossval_bootstrap.py                 # 120 s blocks -> bootstrap_app.json
    uv run --extra ml python tools/crossval_bootstrap.py --block-s 60    # -> bootstrap_app_block60.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np

import crossval_breath_phase_training as cv
from crossval_app_input import rebuilt
from respi_net.phase_metrics import boundary_errors, guard_boundaries, score_phases

OUT_DIR = ROOT / "runs" / "breath_phase" / "crossval_app_input"
SEEDS = (0, 1, 2)


def window_stats(y: np.ndarray, path: np.ndarray, start_s: np.ndarray, fs: float) -> np.ndarray:
    """Per window: correct, scored, matched boundaries, summed |error| (s), false changes, minutes."""

    guarded = guard_boundaries(y, fs)
    offsets = np.arange(y.shape[1]) / fs
    minutes = (y.shape[1] - 1) / fs / 60.0
    rows = []
    for labels, guard, predicted, start in zip(y, guarded, path, start_s):
        scores = score_phases(guard, predicted)
        boundary = boundary_errors(labels, predicted, float(start) + offsets)
        error = boundary.mean_abs_error_s * boundary.matched if boundary.matched else 0.0
        false = int(round(boundary.false_per_minute * minutes)) if math.isfinite(boundary.false_per_minute) else 0
        rows.append((float(np.trace(scores.confusion)), scores.samples, boundary.matched, error, false, minutes))
    return np.asarray(rows, float)


def equal_blocks(run: np.ndarray, start: np.ndarray, block_s: float, stride_s: float = 10.0) -> list[str]:
    """Block key per window: the session's windows in time order split into consecutive near-equal groups.

    The number of blocks is the session length in windows times the stride over ``block_s``, rounded, and at least
    two, so every block covers about ``block_s`` of window starts and no block is a one-window remnant.
    """

    order = sorted(range(len(run)), key=lambda k: (str(run[k]), float(start[k])))
    count = max(2, round(len(order) * stride_s / block_s))
    keys = [""] * len(order)
    for b, part in enumerate(np.array_split(np.asarray(order), count)):
        for k in part:
            keys[int(k)] = str(b)
    return keys


def metrics(stats: np.ndarray) -> np.ndarray:
    """accuracy, boundary error (s), false changes per minute from summed window stats (last axis)."""

    s = stats.sum(axis=-2)
    return np.stack((s[..., 0] / s[..., 1], s[..., 3] / s[..., 2], s[..., 4] / s[..., 5]), axis=-1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--block-s", type=float, default=120.0)
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    network, rules, session, block = [], [], [], []
    per_session = {}
    for fold in cv.FOLDS:
        data = rebuilt(fold, "app")
        index = cv.held_out(data, fold)
        y, start, fs = data.y[index], data.start_s[index], data.fs
        seeds = [window_stats(y, cv.model_paths(cv.run_dir("pretrain", "tcn", s, cv.setup_for(fold)), data, index)["online"], start, fs)
                 for s in SEEDS]
        net = np.stack(seeds)  # seed, window, stat
        det = window_stats(y, cv.detector_paths(data, index)["online"], start, fs)
        network.append(net)
        rules.append(det)
        session += [fold] * len(index)
        run = data.run_id[index].astype(str)
        keys = equal_blocks(run, start, args.block_s)
        block += [f"{fold}/{k}" for k in keys]
        per_session[fold] = {"network": float(metrics(net)[:, 0].mean()), "rules": float(metrics(det)[0]),
                             "windows": int(len(index)), "blocks": len(set(keys)),
                             "block_windows": [keys.count(k) for k in dict.fromkeys(keys)]}
    network = np.concatenate(network, axis=1)
    rules = np.concatenate(rules, axis=0)
    session = np.asarray(session)
    block = np.asarray(block)

    point_net = metrics(network).mean(axis=0)
    point_det = metrics(rules)

    rng = np.random.default_rng(args.seed)
    groups = {}  # session -> list of window-index arrays, one per block
    for fold in cv.FOLDS:
        names = sorted(set(block[session == fold]))
        groups[fold] = [np.flatnonzero(block == name) for name in names]
    draws_net = np.empty((args.reps, 3))
    draws_det = np.empty((args.reps, 3))
    for i in range(args.reps):
        chosen = np.concatenate([groups[f][j] for f in cv.FOLDS for j in rng.integers(0, len(groups[f]), len(groups[f]))])
        draws_net[i] = metrics(network[:, chosen]).mean(axis=0)
        draws_det[i] = metrics(rules[chosen])
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]  # noqa: E731
    names = ("accuracy", "boundary_error_s", "false_per_min")
    result = {
        "block_s": args.block_s, "reps": args.reps, "seed": args.seed, "seeds": list(SEEDS),
        "blocks": {f: len(g) for f, g in groups.items()}, "windows": int(len(session)),
        "network": {n: {"value": float(point_net[k]), "ci95": ci(draws_net[:, k])} for k, n in enumerate(names)},
        "rules": {n: {"value": float(point_det[k]), "ci95": ci(draws_det[:, k])} for k, n in enumerate(names)},
        "difference_network_minus_rules": {n: {"value": float(point_net[k] - point_det[k]), "ci95": ci(draws_net[:, k] - draws_det[:, k])}
                                           for k, n in enumerate(names)},
        "per_session": per_session,
    }
    wins = sum(v["network"] > v["rules"] for v in per_session.values())
    n = len(per_session)
    one_sided = sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n
    result["sign_test"] = {"measure": "accuracy", "network_better": wins, "sessions": n,
                           "p_one_sided": float(one_sided), "p_two_sided": float(min(1.0, 2 * one_sided))}
    OUT = OUT_DIR / ("bootstrap_app.json" if args.block_s == 120 else f"bootstrap_app_block{args.block_s:g}.json")
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    for who in ("network", "rules", "difference_network_minus_rules"):
        print(who, {n: (round(v["value"], 4), [round(x, 4) for x in v["ci95"]]) for n, v in result[who].items()})
    print("blocks", result["blocks"], "windows", result["windows"])
    print("sign test", result["sign_test"])
    print(OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
