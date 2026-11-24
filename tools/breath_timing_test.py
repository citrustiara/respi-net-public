#!/usr/bin/env python
"""Per-breath timing (Ti, Te, I:E, breathing rate) from the breathing-phase network, scored like Tran et al. 2026.

Tran et al. (Sci Rep 16:8256, doi:10.1038/s41598-026-42517-9) compared radar-derived inspiratory time, expiratory
time, I:E ratio and respiratory rate with an impedance reference over 2-minute windows, with equivalence bounds
Ti +-0.3 s, Te +-0.3 s, I:E +-0.2, RR +-2 /min (81.8 / 77.6 / 85.7 / 97.2% of windows within).  Here the same four
quantities come from per-frame phases (exhale / hold / inhale / noise), for the prediction and for the reference in
exactly the same way, and are scored the same way.  Nothing is trained, tuned or fitted.

Breath rule (prediction and reference alike):
  * the phase path is cut into runs; an unlabelled gap (IGNORE) of at most ``FILL_GAP_S`` between two labelled runs
    is split at its middle, longer gaps and noise are "unknown" and no breath may touch them;
  * a breath starts at an inhale onset that follows an exhale or hold, its inhale run gives Ti; an optional hold
    after the inhale, then an exhale run that gives Te; it ends at the next inhale onset (after an optional hold),
    which gives the period and the instantaneous rate 60 / period;
  * Te is the exhale run only: holds (after inhale or after exhale) are excluded.  ``te_incl`` (next inhale onset
    minus the end of this inhale, holds included) is also reported;
  * per 2-minute window (consecutive, from 20 s after the start; a trailing remainder of at least 90 s is a window
    too, so a 2-minute VITALSENSE recording gives one 100 s window): mean Ti, mean Te, I:E = mean Ti / mean Te,
    RR = 60 / mean period over the breaths whose onset lies in the window.  A window needs >= 3 breaths; windows
    where the reference has them and the prediction does not count as outside the bounds;
  * per breath: each reference breath is matched to the nearest predicted inhale onset within 1 s (one to one);
    median absolute errors of Ti, Te, I:E and instantaneous rate over the matched breaths.

Data:
  * the study participant's radar + belt sessions in the cross-validation folds of ``tools/crossval_breath_phase_training.py``
    (reference = belt labels): each held-out session is scored by its fold's ``pretrain`` TCN (the variant chosen by
    validation), three seeds averaged.  The fold's windows (60 s, stride 10 s, causally normalised) are run as the
    cross-validation does and stitched: the first window whole, then the last 10 s of each later window (>= 50 s of
    history, past the normaliser's 30 s, so it equals a continuous causal run);  the other ten sessions with belt
    labels are the second participant's (S02, 2001-11-28) and are in the training split of ``compare_v1`` too, so they are left out;
  * Schellenberger 2020 and Shi 2020 (``tools/breath_external_test.py``) and VITALSENSE-120
    (``tools/breath_external_vitalsense.py``, with its "inhale = down" rule for the Mindray impedance): loaded and
    preprocessed exactly as those scripts (reference phases from the reference by the offline detector, radar
    polarity from the radar's own shape, lag by cross-correlation), the chosen network ``compare_v1/pretrain_tcn_s*``
    unchanged over each whole recording.

Methods: network with the live smoother (causal) and with Viterbi over the whole recording; the rule-based detector
causal and offline.

    uv run --extra ml python tools/breath_timing_test.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np
import torch

from breath_external_test import FS, _band, lag_samples, radar_polarity
from breath_external_test import recordings as schell_shi_recordings
from breath_external_vitalsense import recordings as vitalsense_recordings
from breath_phases_at_night import MODELS
from crossval_breath_phase_training import FOLDS, held_out, setup_for
from respi_net.breath_phases import EXHALE, HOLD, IGNORE, INHALE, label_runs
from respi_net.chest_signal import light_filter
from respi_net.nn_dataset import causal_normalise
from respi_net.phase_baseline import detect_phases
from respi_net.phase_metrics import transition_log_matrix
from respi_net.phase_model import load_checkpoint
from train_breath_phase_model import SMOOTHER_KEYS, forward_split, load_windows, online_windows, viterbi_windows

OUT = ROOT / "runs" / "breath_timing"
CV_DIR = ROOT / "runs" / "breath_phase" / "crossval_v1"
SKIP_S = 20.0
WINDOW_S = 120.0
MIN_LAST_WINDOW_S = 90.0
MIN_BREATHS = 3
FILL_GAP_S = 1.0
MATCH_S = 1.0
UNKNOWN = 9
BOUNDS = {"ti": 0.3, "te": 0.3, "ie": 0.2, "rr": 2.0}
TRAN = {"ti": 81.8, "te": 77.6, "ie": 85.7, "rr": 97.2}
METHODS = ("net_online", "net_viterbi", "det_causal", "det_offline")


# ---------------------------------------------------------------- breaths


def clean_path(path: np.ndarray, fs: float) -> np.ndarray:
    """Short IGNORE gaps split at their middle between the runs around them; long gaps and noise become UNKNOWN."""

    p = np.array(path, dtype=int, copy=True)
    runs = label_runs(p)
    for k, (a, b, lab) in enumerate(runs):
        if lab != IGNORE:
            continue
        if 0 < k < len(runs) - 1 and (b - a) <= FILL_GAP_S * fs:
            mid = (a + b) // 2
            p[a:mid], p[mid:b] = runs[k - 1][2], runs[k + 1][2]
        else:
            p[a:b] = UNKNOWN
    p[(p != EXHALE) & (p != HOLD) & (p != INHALE)] = UNKNOWN
    return p


def breaths(path: np.ndarray, fs: float) -> list[dict[str, float]]:
    """Complete breaths of a phase path (see the module docstring for the rule); times in seconds."""

    runs = label_runs(clean_path(path, fs))
    out = []
    for k, (a, b, lab) in enumerate(runs):
        if lab != INHALE or k == 0 or runs[k - 1][2] not in (EXHALE, HOLD):
            continue
        j = k + 1
        if j < len(runs) and runs[j][2] == HOLD:
            j += 1
        if j >= len(runs) or runs[j][2] != EXHALE:
            continue
        ex_a, ex_b = runs[j][0], runs[j][1]
        n = j + 1
        if n < len(runs) and runs[n][2] == HOLD:
            n += 1
        if n >= len(runs) or runs[n][2] != INHALE:
            continue
        nxt = runs[n][0]
        ti, te, period = (b - a) / fs, (ex_b - ex_a) / fs, (nxt - a) / fs
        out.append({"onset": a / fs, "ti": ti, "te": te, "te_incl": (nxt - b) / fs, "ie": ti / te, "period": period,
                    "rr": 60.0 / period})
    return out


def windows_of(length: int, fs: float) -> list[tuple[float, float]]:
    start, end = SKIP_S, length / fs
    out = []
    while end - start >= WINDOW_S:
        out.append((start, start + WINDOW_S))
        start += WINDOW_S
    if end - start >= MIN_LAST_WINDOW_S:
        out.append((start, end))
    return out


def window_values(bs: list[dict[str, float]], lo: float, hi: float) -> dict[str, float] | None:
    inside = [b for b in bs if lo <= b["onset"] < hi]
    if len(inside) < MIN_BREATHS:
        return None
    ti, te = np.mean([b["ti"] for b in inside]), np.mean([b["te"] for b in inside])
    return {"ti": float(ti), "te": float(te), "te_incl": float(np.mean([b["te_incl"] for b in inside])), "ie": float(ti / te),
            "rr": float(60.0 / np.mean([b["period"] for b in inside])), "breaths": len(inside)}


def match(ref: list[dict[str, float]], pred: list[dict[str, float]]) -> list[tuple[dict, dict]]:
    """Reference breaths to the nearest predicted onset within MATCH_S, one to one (closest pairs first)."""

    if not ref or not pred:
        return []
    r_on, p_on = np.array([b["onset"] for b in ref]), np.array([b["onset"] for b in pred])
    pairs = sorted((abs(r_on[i] - p_on[j]), i, j) for i in range(len(ref)) for j in
                   np.flatnonzero(np.abs(p_on - r_on[i]) <= MATCH_S))
    used_r, used_p, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_r and j not in used_p:
            used_r.add(i); used_p.add(j); out.append((ref[i], pred[j]))
    return out


# ---------------------------------------------------------------- scoring


def score_recordings(items: list[dict[str, Any]], method: str) -> dict[str, Any]:
    """``items``: dicts with ``labels`` and ``method`` paths (each a list of continuous pieces)."""

    win_rows, breath_pairs, n_ref_breaths = [], [], 0
    for item in items:
        for y, p in zip(item["labels"], item[method]):
            rb, pb = breaths(y, FS), breaths(p, FS)
            n_ref_breaths += sum(b["onset"] >= SKIP_S for b in rb)
            breath_pairs += [(r, q) for r, q in match(rb, pb) if r["onset"] >= SKIP_S]
            for lo, hi in windows_of(len(y), FS):
                ref = window_values(rb, lo, hi)
                if ref is None:
                    continue
                win_rows.append((ref, window_values(pb, lo, hi)))
    result: dict[str, Any] = {"windows": len(win_rows), "windows_pred_missing": int(sum(p is None for _, p in win_rows)),
                              "ref_breaths": n_ref_breaths, "matched_breaths": len(breath_pairs),
                              "matched_share": len(breath_pairs) / n_ref_breaths if n_ref_breaths else math.nan}
    for key, bound in BOUNDS.items():
        within = [p is not None and abs(p[key] - r[key]) <= bound for r, p in win_rows]
        errors = [p[key] - r[key] for r, p in win_rows if p is not None]
        result[f"within_{key}_pct"] = 100.0 * float(np.mean(within)) if within else math.nan
        result[f"window_bias_{key}"] = float(np.median(errors)) if errors else math.nan
        result[f"window_mae_{key}"] = float(np.mean(np.abs(errors))) if errors else math.nan
        diffs = [q[key] - r[key] for r, q in breath_pairs]
        result[f"breath_medae_{key}"] = float(np.median(np.abs(diffs))) if diffs else math.nan
        result[f"breath_bias_{key}"] = float(np.median(diffs)) if diffs else math.nan
    within = [p is not None and abs(p["te_incl"] - r["te_incl"]) <= BOUNDS["te"] for r, p in win_rows]
    result["within_te_incl_pct"] = 100.0 * float(np.mean(within)) if within else math.nan
    diffs = [q["te_incl"] - r["te_incl"] for r, q in breath_pairs]
    result["breath_medae_te_incl"] = float(np.median(np.abs(diffs))) if diffs else math.nan
    refs = [r for r, _ in win_rows]
    result["ref_window_median"] = {k: float(np.median([r[k] for r in refs])) if refs else math.nan
                                   for k in ("ti", "te", "te_incl", "ie", "rr")}
    return result


# ---------------------------------------------------------------- network


def ensemble(log_probs: list[np.ndarray]) -> np.ndarray:
    stacked = torch.from_numpy(np.stack(log_probs))
    return (torch.logsumexp(stacked, dim=0) - math.log(len(log_probs))).numpy()


def decode(lp: np.ndarray, transitions: np.ndarray, smoother: dict[str, Any]) -> dict[str, np.ndarray]:
    """[K, n] log-probabilities of one continuous piece -> Viterbi and live-smoother paths."""

    return {"net_viterbi": viterbi_windows(lp[None], transitions)[0], "net_online": online_windows(lp[None], FS, smoother)[0]}


def stitch(starts: np.ndarray, arrays: list[np.ndarray], fs: float, width: int) -> list[list[np.ndarray]]:
    """Per array (each [N, ..., W]): continuous pieces built from the first window whole, then each later window's new tail."""

    order = np.argsort(starts)
    pieces: list[list[list[np.ndarray]]] = []
    cursor = -1
    for i in order:
        s = int(round(starts[i] * fs))
        if cursor < 0 or s > cursor:  # first window or a gap: a new piece from this window whole
            pieces.append([[a[i] for a in arrays]])
        else:
            pieces[-1].append([a[i][..., cursor - s :] for a in arrays])
        cursor = s + width
    return [[np.concatenate([part[k] for part in piece], axis=-1) for piece in pieces] for k in range(len(arrays))]


def belt_items(threads: int) -> list[dict[str, Any]]:
    items = []
    for fold, (session, _) in FOLDS.items():
        data = load_windows(setup_for(fold).finetune)
        index = held_out(data, fold)
        loaded = [load_checkpoint(CV_DIR / fold / f"pretrain_tcn_s{seed}" / "model.pt") for seed in (0, 1, 2)]
        info = loaded[0][1]
        X = data.X[index][:, [data.channels.index(c) for c in info["channels"]]]
        lp = ensemble([forward_split(m, X, torch.device("cpu"))[0] for m, _ in loaded])
        chest = data.X[index, data.channels.index("chest")].astype(float)
        lp_pieces, y_pieces, chest_pieces = stitch(data.start_s[index], [lp, data.y[index], chest], data.fs, data.X.shape[-1])
        transitions = transition_log_matrix(math.log(info["decoding"]["switch_prob"]))
        smoother = {key: info["decoding"][key] for key in SMOOTHER_KEYS}
        item: dict[str, Any] = {"dataset": "belt", "person": "S01", "scenario": fold, "session": session, "labels": y_pieces,
                                **{m: [] for m in METHODS}}
        for lpp, cp in zip(lp_pieces, chest_pieces):
            paths = decode(lpp, transitions, smoother)
            item["net_viterbi"].append(paths["net_viterbi"]); item["net_online"].append(paths["net_online"])
            item["det_offline"].append(detect_phases(cp, FS)); item["det_causal"].append(detect_phases(cp, FS, causal=True))
        item["minutes"] = sum(len(y) for y in y_pieces) / FS / 60.0
        item["pieces"] = len(y_pieces)
        print(f"belt {fold}: {len(index)} windows -> {item['pieces']} piece(s), {item['minutes']:.1f} min", flush=True)
        items.append(item)
    return items


def external_items() -> list[dict[str, Any]]:
    loaded = [load_checkpoint(p) for p in MODELS]
    models, info = [m for m, _ in loaded], loaded[0][1]
    transitions = transition_log_matrix(math.log(info["decoding"]["switch_prob"]))
    smoother = {key: info["decoding"][key] for key in SMOOTHER_KEYS}
    recs = schell_shi_recordings() + vitalsense_recordings()
    print(f"{len(recs)} external recordings", flush=True)
    for r in recs:  # identical to breath_external_test.main / breath_external_vitalsense.main
        ref = light_filter(r["reference"] if r["reference_up_is_inhale"] else -r["reference"], FS)
        chest = light_filter(r["radar"], FS)
        pol = radar_polarity(chest)
        chest = chest * (pol if pol != 0 else 1)
        lag = lag_samples(chest, ref)
        ref = np.roll(ref, -lag)
        r["labels"] = [detect_phases(ref, FS)]
        r["det_offline"], r["det_causal"] = [detect_phases(chest, FS)], [detect_phases(chest, FS, causal=True)]
        feats = np.vstack([chest, np.gradient(chest) * FS, np.zeros_like(chest)])  # echo 0, as breath_external_test
        x = torch.from_numpy(causal_normalise(feats, FS)).float()[None]
        with torch.no_grad():
            lp = ensemble([torch.log_softmax(m(x), dim=1)[0].numpy() for m in models])
        paths = decode(lp, transitions, smoother)
        r["net_viterbi"], r["net_online"] = [paths["net_viterbi"]], [paths["net_online"]]
        del r["radar"], r["reference"]
    return recs


# ---------------------------------------------------------------- report


def groups(items: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for dataset in ("belt", "schellenberger", "shi", "vitalsense"):
        group = [r for r in items if r["dataset"] == dataset]
        if not group:
            continue
        out[f"{dataset} / all"] = group
        if dataset != "shi":
            for scenario in sorted({r["scenario"] for r in group}):
                sub = [r for r in group if r["scenario"] == scenario]
                out[f"{dataset} / {scenario}"] = sub
    return out


def markdown(result: dict[str, Any]) -> str:
    lines = ["Within-bounds share of 2-minute windows (Tran et al. 2026 bounds: Ti +-0.3 s, Te +-0.3 s, I:E +-0.2, "
             f"RR +-2 /min; Tran's radar vs impedance: Ti {TRAN['ti']}%, Te {TRAN['te']}%, I:E {TRAN['ie']}%, RR {TRAN['rr']}%). "
             "Te = exhale run only (holds excluded); 'Te+holds' = next inhale onset minus end of inhale.\n",
             "| group | n rec | windows | method | Ti % | Te % | I:E % | RR % | Te+holds % | no breaths % | "
             "breath MedAE Ti / Te / I:E / RR | matched breaths | ref median Ti / Te / I:E / RR |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, res in result["groups"].items():
        for method in METHODS:
            row = res[method]
            ref = row["ref_window_median"]
            missing = 100.0 * row["windows_pred_missing"] / row["windows"] if row["windows"] else math.nan
            lines.append(f"| {name} | {res['recordings']} | {row['windows']} | {method} | {row['within_ti_pct']:.1f} | "
                         f"{row['within_te_pct']:.1f} | {row['within_ie_pct']:.1f} | {row['within_rr_pct']:.1f} | "
                         f"{row['within_te_incl_pct']:.1f} | {missing:.0f} | {row['breath_medae_ti']:.2f} / "
                         f"{row['breath_medae_te']:.2f} / {row['breath_medae_ie']:.2f} / {row['breath_medae_rr']:.1f} | "
                         f"{100 * row['matched_share']:.0f}% of {row['ref_breaths']} | {ref['ti']:.2f} / {ref['te']:.2f} / "
                         f"{ref['ie']:.2f} / {ref['rr']:.1f} |")
    lines += ["", "Median signed window error (prediction minus reference), Ti s / Te s / I:E / RR /min:\n",
              "| group | " + " | ".join(METHODS) + " |", "|---|" + "---|" * len(METHODS)]
    for name, res in result["groups"].items():
        cells = [" / ".join(f"{res[m][f'window_bias_{k}']:+.2f}" for k in BOUNDS) for m in METHODS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--skip-external", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    items = belt_items(args.threads)
    if not args.skip_external:
        items += external_items()
    result: dict[str, Any] = {
        "settings": {"window_s": WINDOW_S, "min_last_window_s": MIN_LAST_WINDOW_S, "skip_s": SKIP_S, "min_breaths": MIN_BREATHS,
                     "fill_gap_s": FILL_GAP_S, "match_s": MATCH_S, "bounds": BOUNDS, "tran_within_pct": TRAN,
                     "te_rule": "exhale run only, holds excluded (te_incl: holds included)"},
        "belt_sessions": {r["scenario"]: {"session": r["session"], "minutes": r["minutes"], "pieces": r["pieces"]}
                          for r in items if r["dataset"] == "belt"},
        "belt_left_out": "10 sessions of 2001-11-28 (S02): training split of compare_v1 and of every fold",
        "groups": {}}
    for name, sub in groups(items).items():
        result["groups"][name] = {"recordings": len(sub), **{m: score_recordings(sub, m) for m in METHODS}}
        row = result["groups"][name]["net_online"]
        print(f"{name}: {len(sub)} rec, {row['windows']} windows; net_online within Ti/Te/IE/RR "
              f"{row['within_ti_pct']:.0f}/{row['within_te_pct']:.0f}/{row['within_ie_pct']:.0f}/{row['within_rr_pct']:.0f}%", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8")
    table = markdown(result)
    (OUT / "summary.md").write_text(table, encoding="utf-8")
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
