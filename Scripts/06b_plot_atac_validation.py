#!/usr/bin/env python3
"""Box plots of the ATAC enrichment from 06_atac_validation.py, one box per model.

  active      2 states: active;  3 and 4 states: high_active
  background  2 and 3 states: background;  4 states: background_1

The 12 models are drawn in three blocks (2, 3, 4 states); inside a block:
Gaussian z-score, Gaussian global, Laplace z-score, Laplace global.

Per dataset (--run) it writes into <out>/<name>/:
  plot_active_only.png         active regions, one colour per model
  plot_active_background.png   active (blue) and background (grey) regions per model
  box_values.csv               number of genes and median log2 enrichment per box

Example:
  python 06b_plot_atac_validation.py --run "T cell 1 ENCFF669HDJ=atac_Tcell1_thr0.7" \
      --run "T cell 2 ENCFF023VCN=atac_Tcell2_thr0.7" --run "B cell ENCFF564ICK=atac_Bcell_thr0.7" \
      --genes genes_high_intermediate.txt --out atac_plots
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DISTS, SCALINGS = ("gaussian", "laplace"), ("zscore", "global_robust")
ACTIVE_C, BG_C = "#2a78d6", "#9a9a9a"
MODEL_C = {("gaussian", "zscore"): "#9cc9f0", ("gaussian", "global_robust"): "#1f5fa8",
           ("laplace", "zscore"): "#e9cd5f", ("laplace", "global_robust"): "#b2272b"}
BOX_KW = dict(patch_artist=True, showfliers=False, medianprops=dict(color="black", lw=1),
              boxprops=dict(lw=0.6), whiskerprops=dict(lw=0.6, color="#555555"),
              capprops=dict(lw=0), flierprops=dict(ms=1))


def boxes():
    """[(label, n_states, model, background set)] in plot order."""
    out = []
    for n in (2, 3, 4):
        for d in DISTS:
            for sc in SCALINGS:
                out.append((f"{d} {sc.replace('_robust', '')} {n}state", n, f"{d}_{sc}_{n}state",
                            "background_1" if n == 4 else "background"))
    return out


def values(df, model, st, genes):
    v = df[(df.model == model) & (df.set == st)]
    if genes is not None:
        v = v[v.gene_id.isin(genes)]
    return v["log2_enrichment"].dropna().to_numpy()


def _style(ax):
    ax.axhline(0, color="#bbbbbb", lw=0.8, ls="--", zorder=0)
    ax.tick_params(labelsize=8, width=0.6, length=3)
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)
    ax.set_ylabel("log$_2$(observed / shuffled)", fontsize=9)


def _blocks(nstates, gap):
    """x position of every box: boxes of one block touch, `gap` box widths between blocks."""
    pos, seps, x = [], [], 0.0
    for i, n in enumerate(nstates):
        if i and n != nstates[i - 1]:
            seps.append(x + gap / 2)
            x += gap
        pos.append(x + 0.5)
        x += 1
    return np.array(pos), x, seps


def plot_active(act, nstates, path, title, box_width, inch_per_box, gap):
    pos, total, seps = _blocks(nstates, gap)
    cols = list(MODEL_C.values())
    fig, ax = plt.subplots(figsize=(inch_per_box * total + 1.3, 3.6))
    bp = ax.boxplot(act, positions=pos, widths=box_width, **BOX_KW)
    for i, b in enumerate(bp["boxes"]):
        b.set_facecolor(cols[i % len(cols)])
    _style(ax)
    for xs in seps:
        ax.axvline(xs, color="#888888", lw=0.8, ls="--", zorder=0)
    groups = sorted(set(nstates))
    ax.set_xticks([pos[[i for i, n in enumerate(nstates) if n == g]].mean() for g in groups])
    ax.set_xticklabels([f"{n} states" + ("" if n == 2 else "\n(high active)") for n in groups], fontsize=8)
    ax.set_xlim(-0.3, total + 0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="black", lw=0.6) for c in cols]
    ax.legend(handles, [f"{d} {sc.replace('_robust', '')}" for d, sc in MODEL_C], ncol=2, fontsize=6.5,
              frameon=True, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=0.8)
    ax.set_title(title, fontsize=8, pad=32)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pairs(act, bg, labels, nstates, path, title, pair_box_width, pair_gap, inch_per_box, gap):
    pos, total, seps = _blocks(nstates, gap / 2)
    off = (pair_box_width + pair_gap) / 2
    fig, ax = plt.subplots(figsize=(inch_per_box * 2 * total + 1.3, 3.8))
    for j, (data, color) in enumerate([(act, ACTIVE_C), (bg, BG_C)]):
        bp = ax.boxplot(data, positions=pos + (off if j else -off), widths=pair_box_width, **BOX_KW)
        for b in bp["boxes"]:
            b.set_facecolor(color)
    _style(ax)
    for xs in seps:
        ax.axvline(xs, color="#888888", lw=0.8, ls="--", zorder=0)
    ax.set_xticks(pos)
    ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=7)
    ax.set_xlim(-0.15, total + 0.15)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="black", lw=0.6) for c in (ACTIVE_C, BG_C)]
    ax.legend(handles, ["active", "background (4-state: background_1)"], ncol=2, fontsize=6.5,
              frameon=True, loc="lower right", bbox_to_anchor=(1.0, 1.0), handlelength=1.2)
    ax.set_title(title, fontsize=8, loc="left", pad=20)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, help='"NAME=FOLDER" (output of 06_atac_validation.py)')
    p.add_argument("--genes", type=Path, help="restrict to these genes")
    p.add_argument("--box-width", type=float, default=1.0, help="1.0 = boxes touch")
    p.add_argument("--inch-per-box", type=float, default=0.12)
    p.add_argument("--gap", type=float, default=0.6, help="space between the state blocks, in box widths")
    p.add_argument("--pair-box-width", type=float, default=0.3)
    p.add_argument("--pair-gap", type=float, default=0.06)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    genes = None
    if a.genes:
        genes = {l.split()[0].split(".")[0] for l in open(a.genes) if l.strip() and l.upper().startswith("ENSG")}
    spec = boxes()
    labels, nst = [b[0] for b in spec], [b[1] for b in spec]

    for r in a.run:
        name, folder = r.split("=", 1)
        df = pd.read_csv(Path(folder.strip()) / "all_genes_region_stats.csv")
        act = [values(df, m, "active", genes) for _, _, m, _ in spec]
        bg = [values(df, m, bs, genes) for _, _, m, bs in spec]
        missing = [lab for lab, v in zip(labels, act) if len(v) == 0]
        if missing:
            print(f"{name}: no values for {missing}")
        n_genes = df[df.gene_id.isin(genes)].gene_id.nunique() if genes else df.gene_id.nunique()
        od = a.out / re.sub(r"[^\w.-]+", "_", name)
        od.mkdir(parents=True, exist_ok=True)
        title = f"{name} ({n_genes} genes)"
        plot_active(act, nst, od / "plot_active_only.png", title, a.box_width, a.inch_per_box, a.gap)
        plot_pairs(act, bg, labels, nst, od / "plot_active_background.png", title,
                   a.pair_box_width, a.pair_gap, a.inch_per_box, a.gap)
        pd.DataFrame({"box": [l if n == 2 else l + " high" for l, n in zip(labels, nst)],
                      "n_genes_active": [len(v) for v in act],
                      "median_active": [np.median(v) if len(v) else np.nan for v in act],
                      "n_genes_background": [len(v) for v in bg],
                      "median_background": [np.median(v) if len(v) else np.nan for v in bg]}).to_csv(
            od / "box_values.csv", index=False)
        print(f"{name}: {n_genes} genes -> {od}")


if __name__ == "__main__":
    main()
