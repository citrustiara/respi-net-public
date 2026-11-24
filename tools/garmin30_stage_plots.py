"""Figures for tools/garmin30_stage_deps.py (reads runs/garmin30_stages/results.json).

    .venv/bin/python tools/garmin30_stage_plots.py
"""

from __future__ import annotations

import json
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import garmin30_stage_deps as g  # noqa: E402

OUT = g.OUT
PLOTS = OUT / "plots"
STAGE_PL = {"awake": "czuwanie", "light": "płytki", "deep": "głęboki", "rem": "REM"}
STAGE_COL = {"awake": "#2a78d6", "light": "#eb6834", "deep": "#1baf7a", "rem": "#eda100"}  # validated slots 1-4
INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
SET_PL = {"time": "czas", "hr": "tętno", "rr": "oddech", "time+hr": "czas + tętno", "time+rr": "czas + oddech",
          "hr+rr": "tętno + oddech", "time+hr+rr": "czas + tętno + oddech"}
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})


def save(fig, name):
    PLOTS.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(PLOTS / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(PLOTS / f"{name}.pdf")


def fig_dependencies(r):
    share = pd.DataFrame(r["dependencies"]["share_by_hour"]).T
    share.index = share.index.astype(int)
    share = share.sort_index()[list(g.STAGES)]
    table = pd.read_csv(OUT / "dev_minutes_features.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": (1.35, 1.0)})
    bottom = np.zeros(len(share))
    x = share.index.to_numpy()
    for s in g.STAGES:
        a.bar(x, share[s], 0.82, bottom=bottom, color=STAGE_COL[s], edgecolor="white", linewidth=1.0, label=STAGE_PL[s])
        bottom += share[s].to_numpy()
    counts = r["dependencies"]["nights_by_hour"]
    a.set_xticks(x, [f"{h if h < 9 else '9+'}\n({counts[str(h)]})" for h in x])
    a.set_xlabel("godziny od początku snu wg Garmina\n(w nawiasie liczba nocy)")
    a.set_ylabel("udział minut")
    a.set_ylim(0, 1)
    a.grid(axis="x", visible=False)
    a.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.06), frameon=False, fontsize=8.5, handlelength=1.0)
    a.set_title("(a)", loc="left", fontsize=9.5, color=INK)

    offs = {"hr_z": -0.15, "rr_z": 0.15}
    labels = {"hr_z": "tętno", "rr_z": "oddech"}
    marks = {"hr_z": "o", "rr_z": "s"}
    for col in ("hr_z", "rr_z"):
        for i, s in enumerate(g.STAGES):
            v = table.loc[table["stage"] == i, col].dropna()
            q25, q50, q75 = np.percentile(v, [25, 50, 75])
            b.plot([i + offs[col]] * 2, [q25, q75], color=STAGE_COL[s], lw=2.0, solid_capstyle="round")
            b.plot(i + offs[col], q50, marks[col], color=STAGE_COL[s], ms=7, mec="white", mew=1.2,
                   label=labels[col] if i == 0 else None)
    b.axhline(0, color=MUTED, lw=0.8)
    b.set_xticks(range(4), [STAGE_PL[s] for s in g.STAGES])
    b.set_ylabel("odchylenie od mediany nocy (z)")
    b.grid(axis="x", visible=False)
    leg = b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=2, frameon=False, fontsize=8.5)
    for h in leg.legend_handles:
        h.set_color(MUTED)
    b.set_title("(b)", loc="left", fontsize=9.5, color=INK)
    fig.tight_layout()
    save(fig, "zaleznosci")


def fig_models(r):
    sets = list(g.FEATURE_SETS)
    fs = r["feature_sets"]
    rl = r["radar_like_test_only"]
    y = np.arange(len(sets))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, key, ci, title in ((axes[0], "kappa", "kappa_ci", "kappa"), (axes[1], "macro_f1", "macro_f1_ci", "macro-F1")):
        vals = [fs[s][key] for s in sets]
        lo = [fs[s][key] - fs[s][ci][0] for s in sets]
        hi = [fs[s][ci][1] - fs[s][key] for s in sets]
        best = [s == r["best"] or s == "time+rr" for s in sets]
        ax.barh(y, vals, 0.62, color=["#2a78d6" if b_ else "#9ec5f4" for b_ in best])
        ax.errorbar(vals, y, xerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
        ax.plot([rl[s][key] for s in sets], y, "D", color=INK, mfc="white", ms=5.5, mew=1.1,
                label="symulowane błędy w danych testowych")
        ax.set_xlabel(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(fs[s][ci][1] for s in sets) * 1.12)
    axes[0].set_yticks(y, [SET_PL[s] for s in sets])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.6, 1.06), frameon=False, fontsize=8.5)
    fig.tight_layout()
    save(fig, "modele")


def fig_robustness(r):
    rb = r["robustness_best"]
    spec = [("hr_noise", "szum tętna σ [ud./min]"), ("hr_gaps", "braki tętna [udział]"),
            ("hr_peak_retained", "zachowana część\nszczytu tętna"), ("rr_noise", "szum oddechu σ [odd./min]"),
            ("rr_half", "połowa częstości [udział]"), ("rr_gaps", "braki oddechu [udział]"),
            ("onset_shift_min", "przesunięcie początku\nsnu [min]")]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6), sharey=True)
    base = rb["hr_noise"][0]["kappa"]
    for ax, (key, label) in zip(axes.ravel(), spec):
        lv = [p["level"] for p in rb[key]]
        k = [p["kappa"] for p in rb[key]]
        sd = [p["kappa_sd"] for p in rb[key]]
        ax.axhline(base, color=MUTED, lw=0.8, ls=(0, (3, 2)))
        ax.fill_between(lv, np.subtract(k, sd), np.add(k, sd), color="#2a78d6", alpha=0.15, lw=0)
        ax.plot(lv, k, "-o", color="#2a78d6", lw=2, ms=4.5, mec="white", mew=0.8)
        ax.set_xlabel(label, fontsize=8)
        ax.tick_params(labelsize=8)
        if key == "hr_peak_retained":
            ax.invert_xaxis()
    ax = axes.ravel()[-1]
    variant = r["robustness_variant"]
    comb = r["radar_like_test_only"][variant]["kappa"]
    tr = r["radar_like_train_and_test"][variant]["kappa"]
    ax.bar([0, 1, 2], [base, comb, tr], 0.6, color=["#9ec5f4", "#2a78d6", "#184f95"])
    ax.set_xticks([0, 1, 2], ["czyste", "błędy", "błędy\nw uczeniu"], fontsize=7.5)
    ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("kappa")
    axes[0, 0].set_ylim(0, 0.25)
    fig.tight_layout()
    save(fig, "odpornosc")


def fig_radar_night(date="2001-07-15", feature_set="time+rr"):
    df = pd.read_csv(OUT / "minutes.csv", parse_dates=["time"])
    nights = {k: v.reset_index(drop=True) for k, v in df.groupby("night")}
    night = nights[date]
    with np.load(OUT / "heldout_predictions.npz") as predicted:
        rows = [("Stadia Garmina", night["stage"].to_numpy()),
                ("Oddech z zegarka, początek z Garmina", predicted[f"{feature_set}|{date}|watch"]),
                ("Oddech z radaru, początek z radaru", predicted[f"{feature_set}|{date}|radar|radar_onset"])]
    keep = night["stage"].to_numpy() >= 0
    t = night["t_h"].to_numpy()
    level = {0: 3, 3: 2, 1: 1, 2: 0}  # awake top, deep bottom
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 3.6), sharex=True, sharey=True)
    for ax, (name, st) in zip(axes, rows):
        st = np.where(keep, st, -1)
        for c, s in enumerate(g.STAGES):
            m = st == c
            ax.bar(t[m], 0.8, width=1 / 60, bottom=level[c] - 0.4, color=STAGE_COL[s], lw=0)
        k = g.kappa(night["stage"].to_numpy()[keep], st[keep]) if name != "Stadia Garmina" else None
        ax.set_title(name + (f" (kappa {k:.2f})".replace(".", ",") if k is not None else ""), loc="left", fontsize=8.5, color=INK, pad=2)
        ax.set_yticks([3, 2, 1, 0], [STAGE_PL[s] for s in ("awake", "rem", "light", "deep")], fontsize=7.5)
        ax.grid(axis="y", visible=False)
    axes[-1].set_xlabel("godziny od początku przedziału snu wg Garmina")
    fig.tight_layout()
    save(fig, f"noc_{date}")


def main():
    global OUT, PLOTS
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=g.OUT)
    OUT = parser.parse_args().out
    PLOTS = OUT / "plots"
    r = json.loads((OUT / "results.json").read_text())
    fig_dependencies(r)
    fig_models(r)
    fig_robustness(r)
    fig_radar_night("2001-07-15")
    fig_radar_night("2001-02-14")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
