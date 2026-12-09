#!/usr/bin/env python3
"""Model selection across genes from the model_comparison.csv files of `featureseg fit`.

Output (in --out):
  all_models.csv                  LL, AIC, BIC of every gene x model
  best_model_per_gene.csv         best model per gene and scaling (by BIC and by AIC)
  best_model_share.csv            % of genes per best model
  pairwise_bic.csv                % of genes for which the row model has lower BIC than the column model
  model_selection_bars.pdf        share of genes per best model, per scaling and criterion
  pairwise_bic_heatmap.pdf        the pairwise table as heatmaps, one per scaling

Example:
  python model_selection_04.py --results hmm_results --genes genes_high_intermediate.txt --out model_selection
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ORDER = ["G2", "G3", "G4", "L2", "L3", "L4"]
COLORS = {"G2": "#a6cbe8", "G3": "#4a90d9", "G4": "#1f4e8c",
          "L2": "#f6c6a8", "L3": "#ee6a3a", "L4": "#9c2f12"}
SCALING_TITLE = {"zscore": "Per-sample z-score scaling", "global_robust": "Global robust scaling"}


def short(emission, k):
    return f"{emission[0].upper()}{k}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, required=True, help="output folder of 'featureseg fit'")
    p.add_argument("--genes", type=Path, help="restrict to these genes")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    df = pd.concat([pd.read_csv(f) for f in a.results.glob("*/model_comparison.csv")], ignore_index=True)
    if a.genes:
        keep = {l.split()[0] for l in open(a.genes) if l.strip()}
        df = df[df.gene.isin(keep)]
    df["short"] = [short(e, k) for e, k in zip(df.emission, df.n_states)]
    # only genes with all six models of a scaling are compared
    complete = df.groupby(["gene", "scaling"]).short.transform("nunique") == len(ORDER)
    dropped = df.loc[~complete, ["gene", "scaling"]].drop_duplicates()
    df = df[complete]
    a.out.mkdir(parents=True, exist_ok=True)
    df.drop(columns="short").to_csv(a.out / "all_models.csv", index=False)
    if len(dropped):
        dropped.to_csv(a.out / "genes_with_missing_models.csv", index=False)

    best = []
    for crit in ("bic", "aic"):
        b = df.loc[df.groupby(["gene", "scaling"])[crit].idxmin(), ["gene", "scaling", "short"]]
        best.append(b.rename(columns={"short": f"best_{crit}"}).set_index(["gene", "scaling"]))
    best = pd.concat(best, axis=1).reset_index()
    best.to_csv(a.out / "best_model_per_gene.csv", index=False)

    share = []
    for crit in ("bic", "aic"):
        s = best.groupby("scaling")[f"best_{crit}"].value_counts(normalize=True).mul(100)
        share.append(s.rename("pct_genes").reset_index().rename(columns={f"best_{crit}": "model"})
                     .assign(criterion=crit.upper()))
    share = pd.concat(share, ignore_index=True)
    share.to_csv(a.out / "best_model_share.csv", index=False)
    n_genes = best.gene.nunique()
    print(f"{n_genes} genes")
    print(share.round(1).to_string(index=False))

    scalings = [s for s in ("zscore", "global_robust") if s in set(df.scaling)]
    fig, axes = plt.subplots(len(scalings), 1, figsize=(7, 2.6 * len(scalings)), squeeze=False)
    for ax, sc in zip(axes[:, 0], scalings):
        for y, crit in enumerate(("AIC", "BIC")):
            left = 0.0
            sub = share[(share.scaling == sc) & (share.criterion == crit)].set_index("model").pct_genes
            for m in ORDER:
                w = sub.get(m, 0.0)
                if w > 0:
                    ax.barh(y, w, left=left, color=COLORS[m], edgecolor="white", height=0.6)
                    if w >= 5:
                        ax.text(left + w / 2, y, f"{w:.0f}%", ha="center", va="center", fontsize=8,
                                color="white" if m in ("G4", "L4", "G3", "L3") else "black")
                    left += w
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["AIC", "BIC"])
        ax.set_xlim(0, 100)
        ax.set_title(SCALING_TITLE[sc], fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xlabel(f"% of genes (n = {n_genes})")
    names = {"G": "Gaussian", "L": "Laplace"}
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in ORDER]
    fig.legend(handles, [f"{names[m[0]]} {m[1]}" for m in ORDER], ncol=3, loc="upper center",
               frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(a.out / "model_selection_bars.pdf", bbox_inches="tight")
    plt.close(fig)

    pair_rows = []
    fig, axes = plt.subplots(1, len(scalings), figsize=(5.2 * len(scalings), 4.4), squeeze=False)
    for ax, sc in zip(axes[0], scalings):
        wide = df[df.scaling == sc].pivot(index="gene", columns="short", values="bic")[ORDER]
        mat = np.full((6, 6), np.nan)
        for i, r in enumerate(ORDER):
            for j, c in enumerate(ORDER):
                if i != j:
                    mat[i, j] = 100 * np.mean(wide[r] < wide[c])
                    pair_rows.append({"scaling": sc, "row_model": r, "column_model": c, "pct_genes": mat[i, j]})
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=100)
        for i in range(6):
            for j in range(6):
                if i != j:
                    ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if mat[i, j] > 60 else "black")
        ax.set_xticks(range(6))
        ax.set_xticklabels(ORDER)
        ax.set_yticks(range(6))
        ax.set_yticklabels(ORDER)
        ax.set_xlabel("column model")
        ax.set_ylabel("row model")
        ax.set_title(SCALING_TITLE[sc], fontsize=10)
    fig.colorbar(im, ax=axes[0].tolist(), label="% of genes (row model lower BIC)", shrink=0.8)
    fig.savefig(a.out / "pairwise_bic_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(pair_rows).to_csv(a.out / "pairwise_bic.csv", index=False)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
