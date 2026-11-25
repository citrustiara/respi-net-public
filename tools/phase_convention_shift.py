#!/usr/bin/env python
"""Per-boundary-type "convention" lag correction of the phase labels, chosen on validation -- a sensitivity analysis.

``tools/phase_tolerance_sensitivity.py`` moves the whole prediction by one constant lag, picked on the TEST data
(an optimistic upper bound).  One lag cannot fix a method that is late at one kind of boundary only (on other people
the network ends the inhale ~0.2 s late while exhale -> inhale is on time).  Here every boundary TYPE of the
prediction gets its own constant lag:

    inhale_to_exhale   inhale -> exhale
    exhale_to_inhale   exhale -> inhale
    into_hold          exhale or inhale -> hold
    out_of_hold        hold -> exhale or inhale

(boundaries to / from noise or undecided samples are left alone).  :func:`relabel` moves each predicted boundary of a
type earlier by that type's lag (positive = the method was late; negative moves it later), i.e. the samples between
the original and the moved boundary take the label of the other side.  A boundary moves at most up to the original
position of its neighbouring boundary; if two moved boundaries still cross, the segment between them disappears.
Nothing is vacated, so every sample stays scored.  Then accuracy, macro-F1 and hold F1 are scored as usual.

The lags are chosen on VALIDATION data only (grid -1 .. +1 s in 0.05 s steps, two rounds of coordinate ascent over
the four types from 0, criterion: sample accuracy; ties keep the smaller move), per method (and per seed), and applied
unchanged to the test data.  Reported next to them: strict, a +-0.25 s guard around reference changes, the single
global lag chosen on test (as phase_tolerance_sensitivity, optimistic), the single global lag chosen on validation,
and the per-type lags chosen on test (optimistic upper bound of this correction).

* Cross-validation (the 4 leave-one-session-out folds, the CV script's dataset windows): lags chosen per fold, seed
  and method on that fold's validation split (validation session + coach validation runs), applied to its held-out
  session; pooled over folds per seed, mean +- std over seeds.  Methods: variant A (TCN, ``crossval_v1``; live smoother
  and Viterbi) and the rules (realtime and offline).
* External sets (Schellenberger, Shi, VITALSENSE-120; fixed-split A models averaged over 3 seeds with Viterbi, rules
  offline and causal; prepared exactly as ``tools/breath_external_test.py`` / ``breath_external_vitalsense.py``):
  they have no validation split, so two choices are reported.  Primary: a person-level 2-fold split inside each set
  (lags chosen on half of the people, applied to the other half, and the other way round; every person tested once),
  because the convention depends on that set's reference sensor and labelling, which A121 data cannot know.
  Secondary: the lags chosen on the fixed split's A121 validation windows with the same models, applied unchanged
  (does the A121 convention transfer?).

    uv run --extra ml python tools/phase_convention_shift.py           # writes runs/breath_phase/convention_v1/
    uv run --extra ml python tools/crossval_all.py --parts conv         # the same, from the CV runner
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np

from respi_net.breath_phases import EXHALE, HOLD, IGNORE, INHALE
from respi_net.phase_metrics import score_phases

OUT = ROOT / "runs" / "breath_phase" / "convention_v1"
TYPES = ("inhale_to_exhale", "exhale_to_inhale", "into_hold", "out_of_hold")
LAG_MAX_S, LAG_STEP_S = 1.0, 0.05
GUARD_S = 0.25
BASE_GUARD = False  # --base-guard: labels guarded with phase_metrics.guard_boundaries before any column is scored
PERSON_SPLIT_SEED = 20261124


# ------------------------------------------------------------------------------------- relabelling


def boundary_type(before: int, after: int) -> str | None:
    if before == after or before not in (EXHALE, HOLD, INHALE) or after not in (EXHALE, HOLD, INHALE):
        return None
    if after == HOLD:
        return "into_hold"
    if before == HOLD:
        return "out_of_hold"
    return "inhale_to_exhale" if before == INHALE else "exhale_to_inhale"


def relabel(p: np.ndarray, lags: dict[str, int]) -> np.ndarray:
    """``p`` with every boundary of type t moved earlier by ``lags[t]`` samples (see the module docstring)."""

    p = np.asarray(p)
    n = len(p)
    change = np.flatnonzero(p[1:] != p[:-1]) + 1
    if not len(change) or not any(lags.values()):
        return p.copy()
    labels = p[np.r_[0, change]]
    edges = np.r_[0, change, n]
    new = change.astype(np.int64).copy()
    for i, k in enumerate(change):
        kind = boundary_type(int(labels[i]), int(labels[i + 1]))
        if kind and lags.get(kind, 0):
            new[i] = min(max(k - lags[kind], edges[i]), edges[i + 2])  # not past the neighbouring boundaries
    new = np.maximum.accumulate(new)
    return np.repeat(labels, np.diff(np.r_[0, new, n])).astype(p.dtype)


def relabel_all(ps: Iterable[np.ndarray], lags: dict[str, int]) -> list[np.ndarray]:
    return [relabel(p, lags) for p in ps]


# ----------------------------------------------------------------------------------------- scoring


def guard(y: np.ndarray, reach: int) -> np.ndarray:
    from phase_tolerance_sensitivity import guard as tol_guard

    return tol_guard(np.asarray(y), reach)


def shift(p: np.ndarray, lag: int) -> np.ndarray:
    from phase_tolerance_sensitivity import shift as tol_shift

    return tol_shift(np.asarray(p), lag)


def metrics(ys: list[np.ndarray], ps: list[np.ndarray], reach: int = 0) -> dict[str, float]:
    """Accuracy, macro-F1 and hold F1 over the samples labelled in both (as phase_tolerance_sensitivity.accuracy)."""

    y = np.concatenate([guard(a, reach) for a in ys]).astype(int)
    p = np.concatenate([np.asarray(b) for b in ps]).astype(int)
    keep = (y != IGNORE) & (p != IGNORE)
    s = score_phases(y[keep], p[keep])
    return {"accuracy": float(s.accuracy), "macro_f1": float(s.macro_f1),
            "f1_hold": float(s.per_class["hold"]["f1"]) if s.per_class["hold"]["support"] else math.nan}


def _accuracy(ys: list[np.ndarray], ps: list[np.ndarray]) -> float:
    y = np.concatenate(ys).astype(int)
    p = np.concatenate(ps).astype(int)
    keep = (y != IGNORE) & (p != IGNORE)
    return float(np.mean(y[keep] == p[keep])) if keep.any() else math.nan


def lag_grid(fs: float) -> list[int]:
    reach = int(round(LAG_MAX_S * fs))
    step = max(1, int(round(LAG_STEP_S * fs)))
    return sorted(range(-reach, reach + 1, step), key=abs)  # smaller moves first: ties keep them


def choose_global(ys: list[np.ndarray], ps: list[np.ndarray], fs: float) -> int:
    best, best_acc = 0, -1.0
    for lag in lag_grid(fs):
        acc = _accuracy(ys, [shift(p, lag) for p in ps])
        if acc > best_acc + 1e-12:
            best, best_acc = lag, acc
    return best


def choose_per_type(ys: list[np.ndarray], ps: list[np.ndarray], fs: float, rounds: int = 2) -> dict[str, int]:
    lags = {kind: 0 for kind in TYPES}
    current = _accuracy(ys, ps)
    for _ in range(rounds):
        for kind in TYPES:
            for lag in lag_grid(fs):
                if lag == lags[kind]:
                    continue
                trial = {**lags, kind: lag}
                acc = _accuracy(ys, relabel_all(ps, trial))
                if acc > current + 1e-12:
                    lags, current = trial, acc
    return lags


def corrections(val_y, val_p, test_y, test_p, fs: float) -> dict[str, Any]:
    """Every column for one method on one validation / test pair (lists of label rows)."""

    reach = int(round(GUARD_S * fs))
    g_test = choose_global(test_y, test_p, fs)
    g_val = choose_global(val_y, val_p, fs)
    t_val = choose_per_type(val_y, val_p, fs)
    t_test = choose_per_type(test_y, test_p, fs)
    return {
        "paths": {
            "strict": test_p,
            "global_test": [shift(p, g_test) for p in test_p],
            "global_val": [shift(p, g_val) for p in test_p],
            "per_type_val": relabel_all(test_p, t_val),
            "per_type_test": relabel_all(test_p, t_test),
        },
        "y": test_y,
        "reach": reach,
        "lags_s": {"global_test": g_test / fs, "global_val": g_val / fs,
                   "per_type_val": {k: v / fs for k, v in t_val.items()}, "per_type_test": {k: v / fs for k, v in t_test.items()}},
    }


COLUMNS = ("strict", "guard", "global_test", "global_val", "per_type_val", "per_type_test")


def score_columns(ys: list[np.ndarray], paths: dict[str, list[np.ndarray]], reach: int) -> dict[str, dict[str, float]]:
    out = {name: metrics(ys, ps) for name, ps in paths.items()}
    out["guard"] = metrics(ys, paths["strict"], reach)
    return out


def _mean_std(rows: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for column in rows[0]:
        out[column] = {}
        for key in rows[0][column]:
            values = [r[column][key] for r in rows if math.isfinite(r[column][key])]
            out[column][key] = float(np.mean(values)) if values else math.nan
            out[column][f"{key}_std"] = float(np.std(values)) if values else math.nan
    return out


# ------------------------------------------------------------------------------- cross-validation


def crossval(folds: Iterable[str], seeds: Iterable[int], model_dir: Callable[[str, int], Path] | None = None) -> dict[str, Any]:
    import crossval_breath_phase_training as cv
    from train_breath_phase_model import load_windows

    folds, seeds = list(folds), list(seeds)
    model_dir = model_dir or (lambda fold, seed: cv.CV_DIR / fold / f"pretrain_tcn_s{seed}")
    methods = {"A live": ("model", "online"), "A Viterbi": ("model", "viterbi"),
               "rules realtime": ("detector", "online"), "rules offline": ("detector", "viterbi")}
    per_seed: dict[str, dict[int, dict[str, list]]] = {}  # method -> seed -> {"y", column paths..., "lags"}
    fs = 20.0
    cache: dict[tuple[str, int], tuple[dict, dict]] = {}
    for fold in folds:
        data = load_windows(cv.DATA_CV / fold / "dataset_finetune_v1.npz")
        fs = data.fs
        test, val = cv.held_out(data, fold), data.indices("val")
        sources: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
        det_test, det_val = cv.detector_paths(data, test), cv.detector_paths(data, val)
        for name, (kind, decoding) in methods.items():
            sources[name] = {}
            if kind == "detector":
                sources[name][0] = (det_val[decoding], det_test[decoding])
                continue
            for seed in seeds:
                folder = model_dir(fold, seed)
                if (folder / "model.pt").exists():
                    if (fold, seed) not in cache:
                        cache[(fold, seed)] = (cv.model_paths(folder, data, val), cv.model_paths(folder, data, test))
                    sources[name][seed] = (cache[(fold, seed)][0][decoding], cache[(fold, seed)][1][decoding])
        for name, by_seed in sources.items():
            for seed, (pv, pt) in by_seed.items():
                yv, yt = data.y[val], data.y[test]
                if BASE_GUARD:  # score every column with the default tolerance (phase_metrics.GUARD_*)
                    from respi_net.phase_metrics import guard_boundaries
                    yv, yt = guard_boundaries(yv, fs), guard_boundaries(yt, fs)
                result = corrections(list(yv), list(pv), list(yt), list(pt), fs)
                slot = per_seed.setdefault(name, {}).setdefault(seed, {"y": [], "lags": {}, **{c: [] for c in result["paths"]}})
                slot["y"] += result["y"]
                for column, paths in result["paths"].items():
                    slot[column] += paths
                slot["lags"][fold] = result["lags_s"]
        print(f"  convention cv fold {fold} done", flush=True)
    reach = int(round(GUARD_S * fs))
    out: dict[str, Any] = {}
    for name, by_seed in per_seed.items():
        complete = {s: v for s, v in by_seed.items() if len(v["lags"]) == len(folds)}
        if not complete:
            continue
        rows = {s: score_columns(v["y"], {c: v[c] for c in v if c not in ("y", "lags")}, reach) for s, v in complete.items()}
        out[name] = {"scores": _mean_std(list(rows.values())), "seeds": len(rows),
                     "per_seed": rows, "lags_s": {s: v["lags"] for s, v in complete.items()}}
    return out


# ---------------------------------------------------------------------------------- external sets


EXTERNAL_CACHE = ROOT / "data" / "processed" / "breath_phases" / "external_prepared_convention_v1.npz"
_CACHED = ("labels", "network_viterbi", "detector_offline", "detector_causal")


def external_recordings(cache: Path = EXTERNAL_CACHE) -> list[dict]:
    """The prepared external recordings (labels and the three methods' paths).  Read from ``cache`` when it exists
    (so a machine without the 12 GB of raw external data can score them); otherwise prepared from the raw data by
    :func:`prepare_external_recordings` and written there."""

    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            arrays = {key: data[key] for key in _CACHED}
        recs = []
        for row, (a, b) in zip(meta["recordings"], zip(meta["offsets"][:-1], meta["offsets"][1:])):
            recs.append({**row, **{key: arrays[key][a:b] for key in _CACHED}})
        print(f"  external recordings from {cache.relative_to(ROOT)} (models {meta['models']})", flush=True)
        return recs
    recs = prepare_external_recordings()
    offsets = np.cumsum([0] + [len(r["labels"]) for r in recs]).tolist()
    meta = {"recordings": [{"dataset": r["dataset"], "person": str(r["person"])} for r in recs], "offsets": offsets,
            "models": [str(Path(p).relative_to(ROOT)) for p in _models()],
            "note": "prepared as tools/breath_external_test.py: labels = detect_phases on the aligned reference; "
                    "network = fixed-split A (3 seeds averaged), Viterbi; detector offline / causal on the radar chest"}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, meta=np.array(json.dumps(meta)),
                        **{key: np.concatenate([np.asarray(r[key], np.int8) for r in recs]) for key in _CACHED})
    print(f"  wrote {cache.relative_to(ROOT)}", flush=True)
    return recs


def _models() -> list[Path]:
    from breath_phases_at_night import MODELS

    return list(MODELS)


def prepare_external_recordings() -> list[dict]:
    """Prepared exactly as phase_tolerance_sensitivity.external (= breath_external_test.main)."""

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
    for r in recs:
        ref = light_filter(r["reference"] if r["reference_up_is_inhale"] else -r["reference"], bet.FS)
        chest = light_filter(r["radar"], bet.FS)
        pol = bet.radar_polarity(chest)
        chest = chest * (pol if pol != 0 else 1)
        ref = np.roll(ref, -bet.lag_samples(chest, ref))
        r["chest"], r["labels"] = chest, detect_phases(ref, bet.FS)
        r["detector_offline"], r["detector_causal"] = detect_phases(chest, bet.FS), detect_phases(chest, bet.FS, causal=True)
    for r, p in zip(recs, bet.network_paths([r["chest"] for r in recs], models, transitions)):
        r["network_viterbi"] = p
    return recs


def a121_validation_paths() -> tuple[list[np.ndarray], dict[str, list[np.ndarray]], float]:
    """The fixed split's A121 validation windows with the external methods' models and decoders: the 3-seed average
    of the fixed-split A models with Viterbi, the rules offline and causal."""

    import torch

    import compare_breath_phase_training as cmp
    import crossval_breath_phase_training as cv
    from breath_phases_at_night import MODELS
    from respi_net.phase_metrics import transition_log_matrix
    from respi_net.phase_model import load_checkpoint
    from train_breath_phase_model import forward_split, load_windows, select_channels, viterbi_windows

    data = load_windows(cmp.FINETUNE)
    val = data.indices("val")
    stacked = []
    for path in MODELS:
        model, info = load_checkpoint(path)
        lp, _ = forward_split(model, select_channels(data, info["channels"])[val], torch.device("cpu"))
        stacked.append(lp)
    lp = np.logaddexp.reduce(np.stack(stacked), axis=0) - math.log(len(stacked))
    det = cv.detector_paths(data, val)
    paths = {"network_viterbi": list(viterbi_windows(lp, transition_log_matrix(math.log(info["decoding"]["switch_prob"])))),
             "detector_offline": list(det["viterbi"]), "detector_causal": list(det["online"])}
    return list(data.y[val]), paths, data.fs


def external() -> dict[str, Any]:
    import breath_external_test as bet

    recs = external_recordings()
    skip = int(bet.SKIP_S * bet.FS)
    fs = bet.FS
    reach = int(round(GUARD_S * fs))
    a121_y, a121_paths, _ = a121_validation_paths()
    out: dict[str, Any] = {}
    for dataset in ("schellenberger", "shi", "vitalsense"):
        group = [r for r in recs if r["dataset"] == dataset]
        people = sorted({str(r["person"]) for r in group})
        order = list(np.random.default_rng(PERSON_SPLIT_SEED + len(dataset)).permutation(people))
        half = {p: int(i >= len(order) // 2) for i, p in enumerate(order)}
        out[dataset] = {"recordings": len(group), "people": len(people)}
        for method in ("network_viterbi", "detector_offline", "detector_causal"):
            y_all = [np.asarray(r["labels"], int) for r in group]
            p_all = [np.asarray(r[method], int) for r in group]

            def cut(rows):  # the first SKIP_S seconds are not scored, as breath_external_test.score
                return [np.asarray(a)[skip:] for a in rows]

            ys = cut(y_all)
            # person-level 2-fold: lags chosen on one half of the people, applied to the other half
            by_part = {0: [], 1: []}
            for i, r in enumerate(group):
                by_part[half[str(r["person"])]].append(i)
            person_type, person_global, lags = [None] * len(group), [None] * len(group), {}
            for part in (0, 1):
                train = by_part[1 - part]
                t = choose_per_type(cut([y_all[i] for i in train]), cut([p_all[i] for i in train]), fs)
                g = choose_global(cut([y_all[i] for i in train]), cut([p_all[i] for i in train]), fs)
                lags[f"half{part}"] = {"per_type": {k: v / fs for k, v in t.items()}, "global": g / fs}
                for i in by_part[part]:
                    person_type[i] = relabel(p_all[i], t)
                    person_global[i] = shift(p_all[i], g)
            # A121 validation -> applied unchanged
            t_a121 = choose_per_type(a121_y, a121_paths[method], fs)
            g_test = choose_global(ys, cut(p_all), fs)
            t_test = choose_per_type(ys, cut(p_all), fs)
            paths = {"strict": cut(p_all), "global_test": [shift(p, g_test) for p in cut(p_all)],
                     "global_val": cut(person_global), "per_type_val": cut(person_type),
                     "per_type_a121": cut(relabel_all(p_all, t_a121)), "per_type_test": cut(relabel_all(p_all, t_test))}
            out[dataset][method] = {"scores": score_columns(ys, paths, reach),
                                    "lags_s": {"person_split": lags, "a121_val": {k: v / fs for k, v in t_a121.items()},
                                               "global_test": g_test / fs, "per_type_test": {k: v / fs for k, v in t_test.items()}}}
        print(f"  convention external {dataset} done", flush=True)
    return out


# ------------------------------------------------------------------------------------------ report


def _cell(column: dict[str, float] | None, key: str = "accuracy", scale: float = 100, digits: int = 1) -> str:
    if not column or not math.isfinite(column.get(key, math.nan)):
        return "-"
    std = column.get(f"{key}_std")
    if std is not None and math.isfinite(std) and std > 0:
        return f"{scale * column[key]:.{digits}f} ± {scale * std:.{digits}f}"
    return f"{scale * column[key]:.{digits}f}"


def markdown(result: dict[str, Any]) -> str:
    lines = ["## Per-boundary-type lag correction (sensitivity analysis)\n",
             f"Lags: grid ±{LAG_MAX_S:g} s in {LAG_STEP_S:g} s steps, criterion sample accuracy.  'per-type (val)' is the "
             "correction proper (chosen on validation, applied to test); 'global (test)' and 'per-type (test)' are "
             "chosen on the test data itself and therefore optimistic upper bounds.\n"]
    cv = result.get("crossval", {})
    if cv:
        lines += ["### Cross-validation (held-out sessions pooled; mean ± std over seeds)\n",
                  "| method | metric | strict | guard ±0.25 s | global (test, optimistic) | global (val) | per-type (val) | per-type (test, optimistic) |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, row in cv.items():
            for key, scale, digits in (("accuracy", 100, 1), ("macro_f1", 1, 3), ("f1_hold", 1, 2)):
                lines.append(f"| {name} | {key} | " + " | ".join(_cell(row["scores"].get(c), key, scale, digits) for c in COLUMNS) + " |")
        lines += ["", "Per-type lags chosen on validation (s, positive = method late), mean over folds and seeds:\n",
                  "| method | " + " | ".join(TYPES) + " | global (val) | global (test) |", "|---|" + "---|" * (len(TYPES) + 2)]
        for name, row in cv.items():
            flat = [lag for by_fold in row["lags_s"].values() for lag in by_fold.values()]
            lines.append(f"| {name} | " + " | ".join(f"{np.mean([f['per_type_val'][t] for f in flat]):+.2f}" for t in TYPES)
                         + f" | {np.mean([f['global_val'] for f in flat]):+.2f} | {np.mean([f['global_test'] for f in flat]):+.2f} |")
    ext = result.get("external", {})
    if ext:
        lines += ["", "### External sets (fixed-split A, 3 seeds averaged, Viterbi; rules)\n",
                  "'per-type (val)' = person-level 2-fold split inside the set; 'per-type (A121 val)' = lags from the fixed "
                  "split's A121 validation windows, applied unchanged; 'global (val)' = person split.\n",
                  "| set | method | metric | strict | guard ±0.25 s | global (test, optimistic) | global (val) | per-type (val) | per-type (A121 val) | per-type (test, optimistic) |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for dataset, block in ext.items():
            for method, row in block.items():
                if not isinstance(row, dict):
                    continue
                for key, scale, digits in (("accuracy", 100, 1), ("macro_f1", 1, 3), ("f1_hold", 1, 2)):
                    lines.append(f"| {dataset} | {method} | {key} | " + " | ".join(
                        _cell(row["scores"].get(c), key, scale, digits)
                        for c in ("strict", "guard", "global_test", "global_val", "per_type_val", "per_type_a121", "per_type_test")) + " |")
        lines += ["", "Per-type lags (s, positive = method late): person halves / A121 validation:\n"]
        for dataset, block in ext.items():
            for method, row in block.items():
                if isinstance(row, dict):
                    halves = "; ".join(f"{h}: " + ", ".join(f"{t} {v:+.2f}" for t, v in l["per_type"].items())
                                       for h, l in row["lags_s"]["person_split"].items())
                    a121 = ", ".join(f"{t} {v:+.2f}" for t, v in row["lags_s"]["a121_val"].items())
                    lines.append(f"- {dataset} / {method}: {halves} | A121: {a121}")
    return "\n".join(lines) + "\n"


def run(folds: Iterable[str], seeds: Iterable[int], out: Path = OUT, with_external: bool = True) -> dict[str, Any]:
    result = {"crossval": crossval(folds, seeds), "external": external() if with_external else {},
              "grid_s": [-LAG_MAX_S, LAG_MAX_S, LAG_STEP_S], "guard_s": GUARD_S, "criterion": "sample accuracy"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(_plain(result), indent=1, default=float) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(markdown(result), encoding="utf-8")
    return result


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def main() -> int:
    import argparse

    import crossval_breath_phase_training as cv
    import torch

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folds", default=",".join(cv.FOLDS))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--no-external", action="store_true")
    parser.add_argument("--base-guard", action="store_true", help="score on labels with the default tolerance")
    parser.add_argument("--lag-max", type=float, default=LAG_MAX_S, help="lag grid half-width in seconds")
    args = parser.parse_args()
    globals()["LAG_MAX_S"] = args.lag_max
    globals()["BASE_GUARD"] = args.base_guard
    torch.set_num_threads(1)
    result = run([f for f in args.folds.split(",") if f], [int(s) for s in args.seeds.split(",") if s], args.out, not args.no_external)
    print(markdown(result))
    print(f"wrote {args.out / 'summary.json'} and summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
