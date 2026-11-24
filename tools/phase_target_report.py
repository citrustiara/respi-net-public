#!/usr/bin/env python
"""Markdown tables from runs/breath_phase/target_v1/compare.json (and the data/stage summaries).

    .venv/bin/python tools/phase_target_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "breath_phase" / "target_v1"
NAMES = {"current": "obecna", "candidate": "kandydat"}


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def sec(x):
    return "–" if x is None else f"{x:+.2f}"


def row(label, model, r):
    t = r["transitions"]
    return (f"| {label} | {NAMES[model]} | {r['frames']} | {pct(r['accuracy'])} | {f3(r['macro_f1'])} | {f3(r.get('f1_hold'))} | "
            f"{r['found']}/{r['reference_holds']} | {r['false_holds']} | {t['matched']}/{t['reference_changes']} | "
            f"{sec(t['median_frame_s'])} | {sec(t['median_shown_s'])} |")


HEAD = ("| sesja | sieć | ramki | dokładność | macro-F1 | F1 pauzy | pauzy wykryte | pauzy fałszywe | zmiany dopasowane | "
        "mediana przesunięcia zmiany [s] | mediana opóźnienia na ekranie [s] |\n|---|---|---|---|---|---|---|---|---|---|---|")


def main() -> int:
    c = json.loads((OUT / "compare.json").read_text())
    lines = []
    for split in ("test", "val"):
        block = c["a121"][split]
        lines += [f"### A121, {'test' if split == 'test' else 'walidacja'}", "", HEAD]
        for name, models in block["sessions"].items():
            for m in ("current", "candidate"):
                lines.append(row(name.replace("a121_belt_", "").replace("a121_", ""), m, models[m]))
        for m in ("current", "candidate"):
            lines.append(row("**łącznie**", m, block["pooled"][m]))
            if f"pooled_belt_only_{m}" in block:
                lines.append(row("łącznie, tylko sesje z pasem", m, block[f"pooled_belt_only_{m}"]))
        lines.append("")
    lines += ["### Odłożone osoby ze zbiorów zewnętrznych", "",
              "| zbiór | osoby | sieć | dokładność | macro-F1 | F1 pauzy | pauzy wykryte | pauzy fałszywe |", "|---|---|---|---|---|---|---|---|"]
    for ds, b in c["external"].items():
        for m in ("current", "candidate"):
            r = b[m]
            acc = pct(r["accuracy"]) if ds != "mmwave110" else "–"
            mf = f3(r["macro_f1"]) if ds != "mmwave110" else "–"
            lines.append(f"| {ds} | {b['people']} | {NAMES[m]} | {acc} | {mf} | {f3(r.get('f1_hold')) if ds != 'mmwave110' else '–'} | "
                         f"{r['found']}/{r['reference_holds']} | {r['false_holds'] if ds != 'mmwave110' else '–'} |")
    text = "\n".join(lines) + "\n"
    (OUT / "compare_tables.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
