#!/usr/bin/env python3
"""Validate FeatureSeg regions with CRISPRi-tested element-gene pairs (K562).

1. Regions: runs of the top state (active for K=2, high_active for K=3/4) in the
   cleaned labels of the K562 sample.
2. Region score: sum |IG| of K562 inside the region / sum |IG| over the whole
   gene window (APOG-style per-gene normalisation).
3. Elements of the same gene are intersected with the regions (bedtools,
   >= 1 bp overlap); scores of all regions overlapping an element are summed.
4. Only elements scored by every curve are kept (identical element set).
5. Baselines on the same elements: |IG| and H3K27ac of K562, summed over the
   bins overlapping the element / sum over the window.
6. Precision-recall over 10,001 thresholds, AUPRC by the trapezoidal rule.

Ground truth: tab-separated, columns '#chr', 'start', 'end', 'Ensembl ID',
'effect', 'p-adj', 'Significant', 'Screen' (e.g. JointValidatedInteractions_hg38_500kb.txt).

Output (in --out, file names end with --name):
  scored_regions/<gene>.csv                   regions and scores per model (cached)
  combined_validation_table_<name>.tsv        one row per element, all scores
  auprc_summary_<name>.csv
  pr_curve_data_<name>.json
  pr_curve_all<name>.pdf                      all HMM models
  pr_curve_with_signals<name>.pdf             all HMM models + |IG| + H3K27ac
  pr_curve_zscore<name>.pdf                   per-sample z-score models
  pr_curve_global<name>.pdf                   global robust scaling models
  pr_curve_4state_only<name>.pdf              four-state models
  pr_curve_with_signals_zscore<name>.pdf      per-sample z-score models + |IG| + H3K27ac
  pr_curve_with_signals_global<name>.pdf      global robust scaling models + |IG| + H3K27ac
All curves use the same element set: elements scored by every model given in
--models (and by the signals).

Example (all 12 models and both signals):
  python 05_crispri_validation.py --results hmm_results --ig-dir cnn_results --activity-dir binned_activity \
      --ground-truth JointValidatedInteractions_hg38_500kb.txt --genes genes_high_intermediate.txt \
      --name _1462 --out crispri
"""
import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pybedtools
from sklearn.metrics import auc

from featureseg.io import DEFAULT_PATTERN, find_matrix, read_id_list
from featureseg.model import TOP_STATE
from featureseg.regions import parse_bins

ALL_MODELS = [f"{d}_{s}_{k}state" for k in (2, 3, 4) for s in ("zscore", "global_robust")
              for d in ("gaussian", "laplace")]
DIST = {"gaussian": "Gaussian", "laplace": "Laplace"}
SCALE = {"zscore": "per-sample z-score", "global_robust": "global robust scale"}
BIN_NAME = re.compile(r"^.+?[-:]\d+-\d+$")
PALETTE = {(2, "zscore"): "#0077BB", (2, "global_robust"): "#33BBEE", (3, "zscore"): "#EE7733",
           (3, "global_robust"): "#CC3311", (4, "zscore"): "#009988", (4, "global_robust"): "#882255"}


def parse_model(name):
    d, rest = name.split("_", 1)
    s, k = rest.rsplit("_", 1)
    return d, s, int(k.replace("state", ""))


def sample_row(path, sample):
    """Row of one sample from a large samples x bins CSV, read in chunks."""
    for chunk in pd.read_csv(path, index_col=0, chunksize=64):
        chunk.index = chunk.index.astype(str).str.strip()
        if sample in chunk.index:
            return chunk.loc[sample]
    return None


def runs(mask):
    m = np.concatenate([[0], mask.astype(np.int8), [0]])
    d = np.diff(m)
    return np.where(d == 1)[0], np.where(d == -1)[0]


def score_regions(job):
    """Regions of the top state in the sample's labels, scored by their share of sum |IG|."""
    gene, models, a = job
    out = a.out / "scored_regions" / f"{gene}.csv"
    done = out.with_suffix(".models")
    if out.exists() and done.exists() and set(models) <= set(done.read_text().split()):
        return gene, "cached"
    ig = sample_row(find_matrix(gene, a.ig_dir, a.pattern), a.sample)
    if ig is None:
        return gene, "sample not in IG matrix"
    vals = np.abs(ig.to_numpy(dtype=float))
    denom = vals.sum()
    if denom <= 1e-12:
        return gene, "zero attribution"
    bins = parse_bins(ig.index)
    rows = []
    for m in models:
        path = a.results / gene / m / "per_sample_labels.csv.gz"
        if not path.exists():
            continue
        lab = sample_row(path, a.sample)
        if lab is None or len(lab) != len(vals):
            continue
        for s, e in zip(*runs(lab.to_numpy(dtype=object) == TOP_STATE[parse_model(m)[2]])):
            rows.append({"model": m, "chr": bins[s]["chrom"], "start": bins[s]["start"],
                         "end": bins[e - 1]["end"], "score": vals[s:e].sum() / denom})
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["model", "chr", "start", "end", "score"]).to_csv(out, index=False)
    done.write_text("\n".join(models) + "\n")
    return gene, "scored"


def load_ground_truth(path, screen, genes):
    df = pd.read_table(path, dtype=str)
    df = df[df["Screen"] == screen].copy()
    df["gene_id"] = df["Ensembl ID"].str.split(".").str[0]
    df = df[df.gene_id.isin(genes)]
    df["chr"] = df["#chr"].str.replace("^chr", "", regex=True)
    df["start"] = pd.to_numeric(df.start, errors="coerce")
    df["end"] = pd.to_numeric(df.end, errors="coerce")
    df["effect"] = pd.to_numeric(df.effect, errors="coerce")
    df["p_adj"] = pd.to_numeric(df["p-adj"], errors="coerce")
    df["significant"] = df["Significant"].str.lower().isin(["true", "1", "t"])
    df = df.dropna(subset=["start", "end"])
    df["element_id"] = (df.gene_id + ":" + df.chr + ":" + df.start.astype(int).astype(str) + "-"
                        + df.end.astype(int).astype(str))
    return df[["element_id", "gene_id", "chr", "start", "end", "effect", "p_adj", "significant"]] \
        .drop_duplicates("element_id")


def scoped(gene, chrom):
    """Chromosome name that carries the gene, so elements only meet regions of their own gene."""
    return f"{gene}__{str(chrom).replace('chr', '')}"


def model_scores(gt, regions, aggregate):
    if regions.empty:
        return pd.Series(dtype=float)
    gt_bed = pybedtools.BedTool.from_dataframe(pd.DataFrame({
        "chrom": [scoped(g, c) for g, c in zip(gt.gene_id, gt.chr)],
        "start": gt.start.astype(int), "end": gt.end.astype(int), "name": gt.element_id}))
    reg_bed = pybedtools.BedTool.from_dataframe(pd.DataFrame({
        "chrom": [scoped(g, c) for g, c in zip(regions.gene_id, regions.chr)],
        "start": regions.start.astype(int), "end": regions.end.astype(int),
        "name": regions.gene_id, "score": regions.score}))
    hits = gt_bed.intersect(reg_bed, wa=True, wb=True).to_dataframe(
        names=["c", "s", "e", "element_id", "rc", "rs", "re", "rn", "score"], dtype={"element_id": str})
    if hits.empty:
        return pd.Series(dtype=float)
    return hits.groupby("element_id").score.agg(aggregate)


def signal_scores(job):
    """|IG| or H3K27ac of the sample summed over bins overlapping each element / window sum."""
    gene, elements, signal, a = job
    if signal == "ig":
        row = sample_row(find_matrix(gene, a.ig_dir, a.pattern), a.sample)
    else:
        path = a.activity_dir / a.activity_pattern.format(gene=gene)
        df = pd.read_csv(path, sep=r"\s+", index_col=0)
        df.index = df.index.astype(str).str.strip()
        row = df.loc[a.sample] if a.sample in df.index else None
    if row is None:
        return gene, signal, None
    row = row[[bool(BIN_NAME.match(str(c).strip())) for c in row.index]]  # bin columns only
    vals = pd.to_numeric(row, errors="coerce").fillna(0).to_numpy(dtype=float)
    if signal == "ig":
        vals = np.abs(vals)
    denom = vals.sum()
    if denom <= 1e-12:
        return gene, signal, None
    bins = parse_bins(row.index)
    chrom = np.array([b["chrom"].replace("chr", "") for b in bins])
    start = np.array([b["start"] for b in bins])
    end = np.array([b["end"] for b in bins])
    out = {}
    for _, e in elements.iterrows():
        m = (chrom == e.chr) & (start < e.end) & (end > e.start)
        if m.any():
            out[e.element_id] = vals[m].sum() / denom
    return gene, signal, out


def pr_curve(scores, labels, n_steps):
    s = np.abs(scores)
    lo, hi = s.min(), s.max()
    n_true = labels.sum()
    rows = []
    for i in range(n_steps + 1):
        t = lo + (hi - lo) * i / n_steps
        pos = s >= t
        tp, fp = int((pos & labels).sum()), int((pos & ~labels).sum())
        rows.append((t, tp / n_true if n_true else 0.0, tp / (tp + fp) if tp + fp else 0.0))
    return pd.DataFrame(rows, columns=["threshold", "recall", "precision"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, required=True, help="output folder of 'featureseg fit'")
    p.add_argument("--ig-dir", type=Path, nargs="+", required=True, help="folder(s) with the IG matrices")
    p.add_argument("--pattern", default=DEFAULT_PATTERN)
    p.add_argument("--activity-dir", type=Path, help="binned H3K27ac files (needed for --signals h3k27ac)")
    p.add_argument("--activity-pattern", default="{gene}_w1MB_100bs_BinnedActivity.txt.gz")
    p.add_argument("--ground-truth", type=Path, required=True)
    p.add_argument("--screen", default="gschwind")
    p.add_argument("--sample", default="IHECRE00001887", help="sample ID of K562")
    p.add_argument("--genes", type=Path, help="restrict to these genes")
    p.add_argument("--models", nargs="+", default=["all"], help="model folder names, or 'all'")
    p.add_argument("--signals", nargs="*", default=["ig", "h3k27ac"], choices=["ig", "h3k27ac"])
    p.add_argument("--aggregate", default="sum", choices=["sum", "max"])
    p.add_argument("--n-steps", type=int, default=10000)
    p.add_argument("--name", default="", help="suffix for all output file names, e.g. _1462")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-workers", type=int, default=8)
    a = p.parse_args()

    models = ALL_MODELS if a.models == ["all"] else a.models
    genes = sorted(d.name for d in a.results.iterdir() if d.is_dir())
    if a.genes:
        keep = set(read_id_list(a.genes))
        genes = [g for g in genes if g in keep]
    gt = load_ground_truth(a.ground_truth, a.screen, set(genes))
    genes = sorted(set(gt.gene_id))
    print(f"{len(gt)} elements ({int(gt.significant.sum())} significant) in {len(genes)} genes", flush=True)

    with ProcessPoolExecutor(a.n_workers) as ex:
        status = list(ex.map(score_regions, [(g, models, a) for g in genes]))
    bad = [(g, s) for g, s in status if s not in ("scored", "cached")]
    if bad:
        print(f"{len(bad)} genes not scored, e.g. {bad[:3]}")

    regions = []
    for g in genes:
        f = a.out / "scored_regions" / f"{g}.csv"
        if f.exists():
            regions.append(pd.read_csv(f).assign(gene_id=g))
    regions = pd.concat(regions, ignore_index=True)

    table = gt.set_index("element_id")
    for m in models:
        table[f"{m}_score"] = model_scores(gt, regions[regions.model == m], a.aggregate)
        print(f"{m}: {table[f'{m}_score'].notna().sum()} elements scored", flush=True)
    table = table.dropna(subset=[f"{m}_score" for m in models])
    print(f"elements scored by all {len(models)} models: {len(table)}", flush=True)
    if table.empty:
        raise SystemExit("no element is scored by all models; check the model folders and the gene list")

    if a.signals:
        el = table.reset_index()
        jobs = [(g, el[el.gene_id == g], s, a) for g in el.gene_id.unique() for s in a.signals]
        with ProcessPoolExecutor(a.n_workers) as ex:
            for g, s, res in ex.map(signal_scores, jobs):
                if res:
                    table.loc[list(res), f"{s}_score"] = pd.Series(res)
        for s in a.signals:
            if f"{s}_score" not in table:
                table[f"{s}_score"] = np.nan
        table = table.dropna(subset=[f"{s}_score" for s in a.signals])

    n_all, n_sig = len(table), int(table.significant.sum())
    print(f"shared element set: {n_all} pairs, {n_sig} significant (random AUPRC {n_sig / n_all:.3f})")
    a.out.mkdir(parents=True, exist_ok=True)
    table.reset_index().to_csv(a.out / f"combined_validation_table{a.name}.tsv", sep="\t", index=False)

    curves, summary = {}, []
    for key in models + list(a.signals):
        pr = pr_curve(table[f"{key}_score"].to_numpy(), table.significant.to_numpy(), a.n_steps)
        s = pr.sort_values("recall", kind="stable")
        curves[key] = (pr, auc(s.recall, s.precision))
        summary.append({"curve": key, "auprc": curves[key][1], "n_interactions": n_all, "n_significant": n_sig})
    summary = pd.DataFrame(summary).sort_values("auprc", ascending=False)
    summary.to_csv(a.out / f"auprc_summary{a.name}.csv", index=False)
    print(summary.round(4).to_string(index=False))
    with open(a.out / f"pr_curve_data{a.name}.json", "w") as f:
        json.dump({k: v[0].to_dict(orient="list") for k, v in curves.items()}, f)

    def style(key):
        if key == "ig":
            return "IG alone (|IG|)", "#000000", "-", 3.0
        if key == "h3k27ac":
            return "H3K27ac alone", "#7F7F7F", "-", 3.0
        d, sc, k = parse_model(key)
        return f"{k}-state {DIST[d]}, {SCALE[sc]}", PALETTE[(k, sc)], "-" if d == "gaussian" else "--", 2.0

    def plot(keys, title, fname):
        if not keys:
            return
        fig, ax = plt.subplots(figsize=(9, 9))
        ax.set_axisbelow(True)
        ax.grid(True, color="#f2f2f2", linewidth=1)
        for k in sorted(keys, key=lambda k: -curves[k][1]):  # legend sorted by AUPRC
            pr, au = curves[k]
            lab, col, ls, lw = style(k)
            ax.plot(pr.recall, pr.precision, color=col, linestyle=ls, linewidth=lw, label=f"{lab} (AUPRC={au:.3f})")
        ax.set_xlabel("Recall", size=16)
        ax.set_ylabel("Precision", size=16)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.tick_params(axis="both", labelsize=12)
        ax.legend(prop={"size": 8}, loc="upper right")
        ax.set_title(f"{title}\n({n_sig} significant / {n_all} interactions, {a.aggregate})", y=1.02, fontsize=11)
        fig.savefig(a.out / fname, bbox_inches="tight")
        plt.close(fig)

    sig = list(a.signals)
    z = [m for m in models if parse_model(m)[1] == "zscore"]
    g = [m for m in models if parse_model(m)[1] == "global_robust"]
    plot(models, "K562 CRISPRi validation: all HMM models", f"pr_curve_all{a.name}.pdf")
    plot(z, "K562 CRISPRi validation: per-sample z-score", f"pr_curve_zscore{a.name}.pdf")
    plot(g, "K562 CRISPRi validation: global robust scaling", f"pr_curve_global{a.name}.pdf")
    plot([m for m in models if parse_model(m)[2] == 4], "K562 CRISPRi validation: 4-state models",
         f"pr_curve_4state_only{a.name}.pdf")
    if sig:
        plot(z and z + sig, "K562 CRISPRi validation: HMMs + signals, per-sample z-score",
             f"pr_curve_with_signals_zscore{a.name}.pdf")
        plot(g and g + sig, "K562 CRISPRi validation: HMMs + signals, global robust scaling",
             f"pr_curve_with_signals_global{a.name}.pdf")
        plot(models + sig, "K562 CRISPRi validation: all HMM models + signals", f"pr_curve_with_signals{a.name}.pdf")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
