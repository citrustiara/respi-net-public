#!/usr/bin/env python
"""Markdown tables from runs/breath_phase/context_v1/results.json (tools/phase_context_offline.py eval).

    .venv/bin/python tools/phase_context_report.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("CONTEXT_OUT", ROOT / "runs" / "breath_phase" / "context_v1"))
SHIFTS = ["0s", "3s", "6s", "12.7s"]
SHIFT_PL = {"0s": "0 s", "3s": "3 s", "6s": "6 s", "12.7s": "12,7 s"}
DEC_PL = {"argmax": "bez dekodera", "viterbi": "Viterbi", "viterbi_min_hold": "Viterbi, pauzy ≥ 2 s"}


def pl(x, fmt):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else format(x, fmt).replace(".", ",")


def seeds_cell(pooled, shift, dec, key, scale=1.0, fmt=".1f"):
    vals = [pooled[f"{shift}|s{s}|{dec}"][key] for s in range(3) if f"{shift}|s{s}|{dec}" in pooled]
    vals = [v * scale for v in vals if v is not None]
    if not vals:
        return "–"
    return f"{pl(float(np.mean(vals)), fmt)} ± {pl(float(np.std(vals)), fmt)}"


def main() -> int:
    r = json.loads((OUT / "results.json").read_text())
    lines = ["Wybrane epoki: " + ", ".join(f"{k} {v}" for k, v in r["best_epochs"].items()), ""]
    for g, block in r["groups"].items():
        p = block["pooled"]
        mm = g == "mmwave110"
        lines += [f"### {g} ({block['recordings']} nagrań)", ""]
        if not mm:
            lines += ["Trzy ziarna osobno, Viterbi (średnia ± odchylenie):", "",
                      "| przesunięcie | dokładność [%] | macro-F1 | F1 pauzy | fałszywe pauzy ≥ 2 s |", "|---|---|---|---|---|"]
            for s in SHIFTS:
                lines.append(f"| {SHIFT_PL[s]} | {seeds_cell(p, s, 'viterbi', 'accuracy', 100)} | "
                             f"{seeds_cell(p, s, 'viterbi', 'macro_f1', 1, '.3f')} | {seeds_cell(p, s, 'viterbi', 'f1_hold', 1, '.3f')} | "
                             f"{seeds_cell(p, s, 'viterbi', 'false_holds', 1, '.1f')} |")
            lines.append("")
        lines += ["Średnia trzech ziaren (prawdopodobieństwa uśrednione) i reguły offline:", "",
                  "| metoda | dekodowanie | dokładność | macro-F1 | F1 pauzy | pauzy wykryte | fałszywe ≥ 2 s | fałszywe ≥ 1 s | "
                  "różnica macro-F1 do reguł (95% CI) |", "|---|---|---|---|---|---|---|---|---|"]
        boot = block["bootstrap_vs_rules"]
        for s in SHIFTS:
            for dec in DEC_PL:
                x = p[f"{s}|ens|{dec}"]
                ci = boot.get(f"{s}|ens|{dec}", {}).get("macro_f1")
                cis = f"{pl(ci[0], '+.3f')} do {pl(ci[1], '+.3f')}" if ci and not mm else "–"
                lines.append(f"| sieć, przesunięcie {SHIFT_PL[s]} | {DEC_PL[dec]} | {'–' if mm else pl(100 * x['accuracy'], '.1f') + '%'} | "
                             f"{'–' if mm else pl(x['macro_f1'], '.3f')} | {pl(x['f1_hold'], '.3f') if not mm else '–'} | "
                             f"{x['found']}/{x['reference_holds']} | {'–' if mm else x['false_holds']} | {'–' if mm else x['false_holds_1s']} | {cis} |")
        x = p["rules_offline"]
        lines.append(f"| reguły offline | – | {'–' if mm else pl(100 * x['accuracy'], '.1f') + '%'} | {'–' if mm else pl(x['macro_f1'], '.3f')} | "
                     f"{pl(x['f1_hold'], '.3f') if not mm else '–'} | {x['found']}/{x['reference_holds']} | {'–' if mm else x['false_holds']} | "
                     f"{'–' if mm else x['false_holds_1s']} | – |")
        lines.append("")
    text = "\n".join(lines) + "\n"
    (OUT / "tables.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
