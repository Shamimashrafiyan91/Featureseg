#!/usr/bin/env python3
"""Categorise genes by the test-set Pearson correlation of their selected CNN.

For each gene, the run with the lowest validation loss (the selected model) is
taken from <cnn-out>/runs/<gene>_runs.csv (or <gene>_Random_results.csv, the
older file format with columns gene_name, arch, final_val_loss) and the gene is labelled
    high          r >= 0.7
    intermediate  0.4 < r < 0.7
    low           r <= 0.4

Output (in --out):
  gene_categories.csv        gene, category, test_correlation, test_mse, val_loss, architecture, seed
  genes_high_intermediate.txt  input gene list for the HMM step
  cnn_summary.txt            number of genes, median/mean r and MSE, % per category

Example:
  python 02_categorize_genes.py --cnn-out cnn_results --out cnn_results
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def categorize(r, high=0.7, low=0.4):
    if pd.isna(r):
        return "failed"
    if r >= high:
        return "high"
    if r > low:
        return "intermediate"
    return "low"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cnn-out", type=Path, required=True, help="output folder of 01_train_cnn.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--genes", type=Path, help="restrict to these genes (one per line)")
    p.add_argument("--high", type=float, default=0.7)
    p.add_argument("--low", type=float, default=0.4)
    a = p.parse_args()

    rename = {"gene_name": "gene", "arch": "architecture", "final_val_loss": "val_loss"}
    files = sorted((a.cnn_out / "runs").glob("*_runs.csv")) + sorted((a.cnn_out / "runs").glob("*_Random_results.csv"))
    rows = []
    for f in files:
        runs = pd.read_csv(f).rename(columns=rename).dropna(subset=["val_loss"])
        if runs.empty:
            continue
        best = runs.loc[runs.val_loss.idxmin()].copy()
        if "gene" not in best.index:
            best["gene"] = f.name.split("_")[0]
        rows.append(best)
    df = pd.DataFrame(rows).reset_index(drop=True)
    if a.genes:
        keep = {l.split()[0] for l in open(a.genes) if l.strip()}
        df = df[df.gene.isin(keep)]
    df["category"] = [categorize(r, a.high, a.low) for r in df.test_correlation]
    cols = ["gene", "category", "test_correlation", "test_mse", "val_loss", "architecture", "seed"]
    df = df[cols].sort_values("test_correlation", ascending=False)

    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "gene_categories.csv", index=False)
    kept = df[df.category.isin(["high", "intermediate"])].gene
    kept.to_csv(a.out / "genes_high_intermediate.txt", index=False, header=False)

    pct = df.category.value_counts(normalize=True) * 100
    lines = [f"genes with a selected model: {len(df)}",
             f"test Pearson r: median {df.test_correlation.median():.3f}, mean {df.test_correlation.mean():.3f}",
             f"test MSE (log2 expression): median {df.test_mse.median():.3f}, mean {df.test_mse.mean():.3f}",
             *[f"{c}: {int((df.category == c).sum())} ({pct.get(c, 0):.1f}%)" for c in ("high", "intermediate", "low")],
             f"high + intermediate: {len(kept)}"]
    (a.out / "cnn_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
