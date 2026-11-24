#!/usr/bin/env python
"""External test of the breathing-phase network on VITALSENSE-120 (122.5 GHz FMCW, 24 people lying, ~0.6 m).

Wu et al. 2026 (Scientific Data; CORA doi:10.34810/data2962, CC0): per person a 2-minute *Resting* and a 2-minute
*Apnea* recording (deliberate breath holds of 10-20 s).  Released: the radar's chest displacement ``VitalSig`` at the
radar frame rate ``Radar.fs`` and a Mindray monitor's respiratory impedance (``respiration``, ``Fs_resp``) plus ECG
and pleth.  Physically impedance rises on inhalation (Schellenberger's ``tfm_z0``: "inhale = up"), but the released
Mindray trace runs the other way: the breath-shape polarity test (inhaling is quicker than exhaling; right in 99% of
Schellenberger's impedance recordings) calls it upside down in 10 of the 11 decided Apnea recordings checked first
(VS01-VS13), and it correlates +0.7..+0.9 at ~0 s lag with the radar trace, which the same test also calls upside down
(a distance, growing on exhalation) -- the authors' own cross-correlation finds the two in phase within 35 ms.  So
the reference is taken as "inhale = down" here, decided from the reference's shape before any scoring.

Everything else exactly as ``tools/breath_external_test.py`` (the Schellenberger/Shi test), whose functions are
reused: both signals to 20 Hz, ``light_filter``; reference phases by the deterministic detector (offline settings);
radar polarity from the radar alone by the shape of the breath; radar-reference lag by cross-correlation within
+-1.5 s and the labels shifted; the chosen network (TCN pretrained + fine-tuned, 3 seeds averaged, echo channel 0
as that script and the belt pretraining) over each whole recording with its causal normalisation, Viterbi; scored
after the first 20 s; the detector on the radar offline and causal scored the same way.  Nothing is fitted here.

    uv run --extra ml python tools/breath_external_vitalsense.py
"""

from __future__ import annotations

import argparse
from fractions import Fraction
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
import scipy.io as sio
from scipy.signal import resample_poly
import torch

from breath_external_test import FS, _band, lag_samples, network_paths, radar_polarity, score
from breath_phases_at_night import MODELS
from respi_net.chest_signal import light_filter
from respi_net.phase_baseline import detect_phases
from respi_net.phase_metrics import transition_log_matrix
from respi_net.phase_model import load_checkpoint

DATA = ROOT / "data" / "external" / "vitalsense120"
OUT = ROOT / "runs" / "breath_external_vitalsense"


def to_20hz(x: np.ndarray, fs: float) -> np.ndarray:
    ratio = Fraction(FS / fs).limit_denominator(1000)
    x = np.asarray(x, float).ravel()
    return resample_poly(x - x.mean(), ratio.numerator, ratio.denominator)


def _scalar(value: Any) -> float:
    return float(np.asarray(value).squeeze())


def recordings(data: Path = DATA) -> list[dict[str, Any]]:
    out = []
    for radar_path in sorted(data.glob("VS*_*.mat")):
        if radar_path.stem.endswith("_Mindray"):
            continue
        ref_path = radar_path.with_name(f"{radar_path.stem}_Mindray.mat")
        if not ref_path.exists():
            print(f"skip {radar_path.name}: no reference file", flush=True)
            continue
        r = sio.loadmat(radar_path, squeeze_me=True, struct_as_record=False)
        m = sio.loadmat(ref_path, squeeze_me=True)
        fs_radar = _scalar(r["Radar"].fs)
        radar = to_20hz(r["VitalSig"], fs_radar)
        resp = np.asarray(m["respiration"], float).ravel()
        if np.mean(np.isfinite(resp)) < 0.9:
            print(f"skip {radar_path.name}: reference {100 * np.mean(~np.isfinite(resp)):.0f}% missing", flush=True)
            continue
        resp = np.where(np.isfinite(resp), resp, np.nanmedian(resp))
        ref = to_20hz(resp, _scalar(m["Fs_resp"]))
        n = min(len(radar), len(ref))
        person, scenario = radar_path.stem.split("_", 1)
        out.append({"dataset": "vitalsense", "person": person, "scenario": scenario, "radar": radar[:n], "reference": ref[:n],
                    "reference_up_is_inhale": False, "fs_radar": fs_radar, "fs_resp": _scalar(m["Fs_resp"]),
                    "length_mismatch_s": (len(radar) - len(ref)) / FS})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    loaded = [load_checkpoint(p) for p in MODELS]
    models = [m for m, _ in loaded]
    transitions = transition_log_matrix(math.log(loaded[0][1]["decoding"]["switch_prob"]))
    recs = recordings(args.data)
    print(f"{len(recs)} recordings; radar fs {sorted({round(r['fs_radar'], 2) for r in recs})}, "
          f"reference fs {sorted({r['fs_resp'] for r in recs})}; radar-minus-reference length (s) "
          f"{min(r['length_mismatch_s'] for r in recs):+.2f}..{max(r['length_mismatch_s'] for r in recs):+.2f}", flush=True)
    for r in recs:  # identical to breath_external_test.main
        ref = light_filter(r["reference"] if r["reference_up_is_inhale"] else -r["reference"], FS)
        chest = light_filter(r["radar"], FS)
        pol = radar_polarity(chest)
        corr = np.corrcoef(_band(chest, FS), _band(ref, FS))[0, 1]
        r["polarity_by_shape"], r["polarity_by_reference"] = pol, int(np.sign(corr))
        chest = chest * (pol if pol != 0 else 1)
        lag = lag_samples(chest, ref)
        ref = np.roll(ref, -lag)
        r["lag_s"] = lag / FS
        r["band_corr_after_lag"] = float(np.corrcoef(_band(chest, FS), _band(ref, FS))[0, 1])
        r["chest"], r["labels"] = chest, detect_phases(ref, FS)
        r["det_offline"], r["det_causal"] = detect_phases(chest, FS), detect_phases(chest, FS, causal=True)
    for r, p in zip(recs, network_paths([r["chest"] for r in recs], models, transitions)):
        r["net"] = p
    decided = [r for r in recs if r["polarity_by_shape"] != 0]
    result: dict[str, Any] = {
        "recordings": len(recs), "people": len({r["person"] for r in recs}),
        "polarity_agreement": float(np.mean([r["polarity_by_shape"] == r["polarity_by_reference"] for r in decided])) if decided else math.nan,
        "polarity_unsure": float(np.mean([r["polarity_by_shape"] == 0 for r in recs])),
        "lag_median_s": float(np.median([r["lag_s"] for r in recs])),
        "lag_at_search_limit": int(sum(abs(r["lag_s"]) >= 1.5 - 1e-9 for r in recs)),
        "band_corr_median": float(np.median([r["band_corr_after_lag"] for r in recs])),
        "per_recording": [{k: r[k] for k in ("person", "scenario", "polarity_by_shape", "polarity_by_reference", "lag_s", "band_corr_after_lag")}
                          for r in recs],
        "scenarios": {}}
    groups = {"all": recs, **{sc: [r for r in recs if r["scenario"] == sc] for sc in sorted({r["scenario"] for r in recs})},
              # an undecided polarity leaves the trace as recorded (as breath_external_test), upside down for this radar
              "polarity decided": decided, **{f"{sc}, polarity decided": [r for r in decided if r["scenario"] == sc]
                                              for sc in sorted({r["scenario"] for r in decided})}}
    for scenario, sub in groups.items():
        if len(sub) < 2:
            continue
        result["scenarios"][scenario] = {name: score([r["labels"] for r in sub], [r[key] for r in sub])
                                         for name, key in (("network", "net"), ("detector_offline", "det_offline"), ("detector_causal", "det_causal"))}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8")
    lines = [f"### vitalsense: {result['recordings']} recordings, {result['people']} people; radar polarity by shape agrees with the "
             f"reference in {100 * result['polarity_agreement']:.0f}% (unsure {100 * result['polarity_unsure']:.0f}%); median lag "
             f"{result['lag_median_s']:+.2f} s ({result['lag_at_search_limit']} at the +-1.5 s limit); median band correlation after "
             f"the lag {result['band_corr_median']:.2f}\n",
             "| scenario | n | method | accuracy % | macro-F1 | F1 exhale/hold/inhale | boundary error s | false /min | holds >= 5 s found |",
             "|---|---|---|---|---|---|---|---|---|"]
    for scenario, methods in result["scenarios"].items():
        for name, row in methods.items():
            f = row["f1"]
            f1 = " / ".join(f"{f.get(c, float('nan')):.2f}" for c in ("exhale", "hold", "inhale"))
            lines.append(f"| {scenario} | {row['recordings']} | {name} | {100 * row['accuracy']:.1f} | {row['macro_f1']:.3f} | {f1} | "
                         f"{row['boundary_error_s']:.2f} | {row['false_per_min']:.1f} | {row['holds_found']} of {row['holds']} |")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
