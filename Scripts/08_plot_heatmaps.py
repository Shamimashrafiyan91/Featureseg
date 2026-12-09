#!/usr/bin/env python3
"""Sample x bin state heatmaps of the per-sample segmentations, and a cell-type test.

Rows = samples of the --top-n cell types with the most samples (default 10),
columns = genomic bins in their fixed order, colour = cleaned state label.
Samples are ordered by hierarchical clustering of their label patterns
(Hamming distance, average linkage); the dendrogram and a cell-type strip are
drawn on the left. Cell types are only used for colouring, not for clustering.

Cell-type test (written next to each heatmap): per sample the % of bins in the
top state (active for 2 states, high_active for 3 and 4 states). Each cell type
(with >= --min-n samples) is compared with all other shown samples by a
one-sided Mann-Whitney U test (higher than the rest), with Benjamini-Hochberg
FDR across cell types; a Kruskal-Wallis test compares all cell types.

Models are given as short codes (G2, G3, G4 = Gaussian, L2, L3, L4 = Laplace)
together with --scalings, or as full folder names (e.g. laplace_zscore_4state).
Genes are given as Ensembl IDs, or as symbols together with --gene-names.

Output (in --out/<gene>[_<symbol>]/, file names end with --suffix):
  <model>_heatmap.png
  <model>_per_sample.csv        sample, celltype, pct_top_state
  <model>_celltype_test.csv     per cell type: n, median/mean %, ratio to the rest, p, FDR, Kruskal-Wallis p
  <model>_celltype_test.pdf     % top state per cell type, red = higher than the rest at FDR < 0.05

Example:
  python 08_plot_heatmaps.py --results hmm_results --metadata sample_metadata.csv \
      --genes CD3D KLC4 --gene-names gene_names.csv --models G4 L4 --scalings zscore global_robust --out heatmaps
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist
from scipy.stats import kruskal, mannwhitneyu

from featureseg.model import STATE_NAMES, TOP_STATE

STATE_COLORS = {
    2: {"background": "#FFFFFF", "active": "#4C72B0"},
    3: {"background": "#FFFFFF", "low_active": "#86b6ef", "high_active": "#104281"},
    4: {"background_1": "#FFFFFF", "background_2": "#d9d9d9", "low_active": "#86b6ef", "high_active": "#104281"},
}
OTHER_COLOR = "#d9d9d9"
EMISSION = {"G": "gaussian", "L": "laplace"}


def model_names(models, scalings):
    out = []
    for m in models:
        if len(m) == 2 and m[0].upper() in EMISSION and m[1] in "234":
            out += [f"{EMISSION[m[0].upper()]}_{s}_{m[1]}state" for s in scalings]
        else:
            out.append(m)
    return list(dict.fromkeys(out))


def resolve_genes(queries, names_file):
    """[(gene_id, symbol)] from Ensembl IDs or symbols."""
    sym = {}
    if names_file:
        t = pd.read_csv(names_file, sep=None, engine="python", dtype=str)
        id_col = "gene_id" if "gene_id" in t else t.columns[0]
        sym_col = next((c for c in ("symbol", "gene_name", "gene") if c in t), t.columns[1])
        sym = dict(zip(t[id_col].str.strip(), t[sym_col].str.strip()))
    by_sym = {s.upper(): g for g, s in sym.items()}
    out = []
    for q in queries:
        if q.upper().startswith("ENSG"):
            out.append((q, sym.get(q, "")))
        elif q.upper() in by_sym:
            out.append((by_sym[q.upper()], q))
        else:
            raise SystemExit(f"{q}: not an Ensembl ID and not found in --gene-names")
    return out


def encode(labels, k):
    arr = labels.to_numpy(dtype=object)
    bad = set(pd.unique(arr.ravel())) - set(STATE_NAMES[k])
    if bad:
        raise ValueError(f"unexpected labels {bad} for {k} states")
    coded = np.zeros(arr.shape, dtype=np.int8)
    for i, s in enumerate(STATE_NAMES[k]):
        coded[arr == s] = i
    return coded


def heatmap(labels, cts, k, order_all, top_n, title, path):
    names = STATE_NAMES[k]
    colors = STATE_COLORS[k]
    coded = encode(labels, k)
    n = coded.shape[0]
    counts = cts.value_counts()
    named = [c for c in order_all if c in counts.index and c != "Unknown"] + \
            [c for c in counts.index if c != "Unknown" and c not in order_all]
    top = named[:top_n] if top_n > 0 else named
    pal = list(plt.get_cmap("tab10").colors) if len(top) <= 10 else \
        list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("tab20b").colors) + list(plt.get_cmap("tab20c").colors)
    lookup = dict(zip(top, pal))
    row_cols = np.array([lookup.get(c, to_rgb(OTHER_COLOR)) for c in cts.to_numpy()])

    fig = plt.figure(figsize=(14, max(7.5, 0.03 * n)))
    ax_d = fig.add_axes([0.00, 0.05, 0.10, 0.85])
    ax_s = fig.add_axes([0.102, 0.05, 0.015, 0.85])
    ax_h = fig.add_axes([0.125, 0.05, 0.70, 0.85])
    if n > 2:
        dn = dendrogram(linkage(pdist(coded, metric="hamming"), method="average"), orientation="left", ax=ax_d,
                        no_labels=True, link_color_func=lambda _: "#333333")
        order = np.array(dn["leaves"])
        ax_d.set_ylim(0, 10 * n)
        ax_d.invert_yaxis()
    else:
        order = np.arange(n)
    ax_d.axis("off")
    ax_s.imshow(row_cols[order][:, None, :], aspect="auto", interpolation="nearest", rasterized=True)
    ax_h.imshow(coded[order], aspect="auto", cmap=ListedColormap([colors[s] for s in names]),
                vmin=-0.5, vmax=k - 0.5, interpolation="nearest", rasterized=True)
    for ax in (ax_s, ax_h):
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    ax_h.set_xlabel("Genomic bin (fixed order)")
    frac = ", ".join(f"{s} {np.mean(coded == i):.1%}" for i, s in enumerate(names) if not s.startswith("background"))
    ax_h.text(0, -0.035, f"bins called: {frac}", transform=ax_h.transAxes, va="top", fontsize=8, color="#52514e")
    fig.suptitle(title, x=0.47, y=0.985, fontsize=12)

    leg = fig.legend(handles=[Patch(facecolor=colors[s], edgecolor="black", label=s) for s in names],
                     title="State", loc="upper left", bbox_to_anchor=(0.835, 0.93))
    handles = [Patch(facecolor=lookup[c], edgecolor="black", label=f"{c} (n={counts[c]})") for c in top]
    if len(named) > len(top):
        handles.append(Patch(facecolor=OTHER_COLOR, edgecolor="black",
                             label=f"other (n={int(counts.drop(top).sum())})"))
    head = "Cell types shown" if len(top) == len(named) else f"Top {len(top)} cell types"
    fig.legend(handles=handles, title=f"{head} ({len(named)})", loc="upper left",
               bbox_to_anchor=(0.835, 0.93 - 0.032 * (k + 2)), fontsize=8 if len(handles) <= 20 else 7,
               title_fontsize=9, ncol=1 if len(handles) <= 30 else 2, handlelength=1.2, columnspacing=0.8)
    fig.add_artist(leg)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty(len(p))
    out[o] = np.minimum(q, 1)
    return out


def celltype_test(df, min_n):
    rows = []
    for g, sub in df.groupby("celltype"):
        if g == "Unknown" or len(sub) < min_n:
            continue
        rest = df.loc[df.celltype != g, "pct_top_state"]
        x = sub["pct_top_state"]
        rows.append({"celltype": g, "n": len(sub), "median_pct": x.median(), "mean_pct": x.mean(),
                     "rest_median_pct": rest.median(), "rest_mean_pct": rest.mean(),
                     "ratio_mean_vs_rest": x.mean() / rest.mean() if rest.mean() > 0 else np.nan,
                     "p_higher_than_rest": mannwhitneyu(x, rest, alternative="greater").pvalue})
    s = pd.DataFrame(rows)
    s["fdr"] = bh(s.p_higher_than_rest)
    s = s.sort_values("median_pct", ascending=False).reset_index(drop=True)
    groups = [df.loc[df.celltype == g, "pct_top_state"] for g in s.celltype]
    kw = kruskal(*groups) if len(groups) > 1 else None
    s["kruskal_wallis_H"] = kw.statistic if kw else np.nan
    s["kruskal_wallis_p"] = kw.pvalue if kw else np.nan
    return s, kw


def test_plot(df, s, kw, top_label, title, path):
    data = [df.loc[df.celltype == g, "pct_top_state"].to_numpy() for g in s.celltype]
    fig, ax = plt.subplots(figsize=(max(8, 0.35 * len(s) + 3), 6))
    bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
    for patch, fdr in zip(bp["boxes"], s.fdr):
        patch.set_facecolor("#d62728" if fdr < 0.05 else "#c7c7c7")
        patch.set_edgecolor("#333333")
    for i, d in enumerate(data, 1):
        ax.scatter(np.random.default_rng(i).normal(i, 0.08, len(d)), d, s=5, color="k", alpha=0.5, zorder=3)
    ax.axhline(df.pct_top_state.median(), color="#1f77b4", lw=1, ls="--", label="median of all samples")
    ax.set_xticks(range(1, len(s) + 1))
    ax.set_xticklabels([f"{g} (n={n})" for g, n in zip(s.celltype, s.n)], rotation=60, ha="right", fontsize=7)
    ax.set_ylabel(f"% of bins {top_label} per sample")
    kwt = f"Kruskal-Wallis: H={kw.statistic:.1f}, p={kw.pvalue:.2g}" if kw else ""
    ax.set_title(f"{title}\n{kwt}   red = higher than all other samples (one-sided Mann-Whitney, BH FDR<0.05)",
                 fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, required=True, help="output folder of 'featureseg fit'")
    p.add_argument("--metadata", type=Path, required=True, help="CSV with columns sample_id and celltype")
    p.add_argument("--celltype-col", default="celltype")
    p.add_argument("--genes", nargs="+", required=True, help="Ensembl IDs or gene symbols")
    p.add_argument("--gene-names", type=Path, help="table with gene_id and symbol (needed for symbols)")
    p.add_argument("--models", nargs="+", required=True, help="G2 G3 G4 L2 L3 L4, or full model folder names")
    p.add_argument("--scalings", nargs="+", default=["zscore", "global_robust"],
                   choices=["zscore", "global_robust"], help="used with the short model codes")
    p.add_argument("--top-n", type=int, default=10, help="cell types with the most samples (0 = all samples)")
    p.add_argument("--min-n", type=int, default=3, help="cell types with fewer samples are left out of the test")
    p.add_argument("--suffix", default="", help="added to every output file name")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    meta = pd.read_csv(a.metadata, dtype=str)
    meta["sample_id"] = meta["sample_id"].str.strip()
    ct_all = meta.drop_duplicates("sample_id").set_index("sample_id")[a.celltype_col].str.strip()
    models = model_names(a.models, a.scalings)

    for gene, symbol in resolve_genes(a.genes, a.gene_names):
        out = a.out / (f"{gene}_{symbol}" if symbol else gene)
        for model in models:
            path = a.results / gene / model / "per_sample_labels.csv.gz"
            if not path.exists():
                print(f"{gene} {model}: no labels at {path}, skipped")
                continue
            k = int(model.rsplit("_", 1)[1].replace("state", ""))
            labels = pd.read_csv(path, index_col=0)
            labels.index = labels.index.astype(str).str.strip()
            cts = ct_all.reindex(labels.index).fillna("Unknown")
            order_all = [c for c in cts.value_counts().index if c != "Unknown"]  # colour order: all samples
            note = ""
            if a.top_n > 0:
                top = order_all[:a.top_n]
                keep = cts.isin(top).to_numpy()
                labels, cts = labels.loc[keep], cts[keep]
                note = f", top {len(top)} cell types"
            title = (f"{gene}{f' ({symbol})' if symbol else ''} -- {model}\nsamples clustered by label pattern (Hamming, average linkage)"
                     f", n={labels.shape[0]}{note}")
            heatmap(labels, cts, k, order_all, a.top_n, title, out / f"{model}_heatmap{a.suffix}.png")

            top_state = TOP_STATE[k]
            df = pd.DataFrame({"sample": labels.index, "celltype": cts.to_numpy(),
                               "pct_top_state": 100 * (labels.to_numpy(dtype=object) == top_state).mean(axis=1)})
            df.to_csv(out / f"{model}_per_sample{a.suffix}.csv", index=False)
            s, kw = celltype_test(df, a.min_n)
            s.to_csv(out / f"{model}_celltype_test{a.suffix}.csv", index=False)
            test_plot(df, s, kw, top_state, f"{symbol or gene}  {model}", out / f"{model}_celltype_test{a.suffix}.pdf")
            sig = s[s.fdr < 0.05]
            kwp = f"{kw.pvalue:.2g}" if kw else "n/a"
            print(f"{symbol or gene} {model}: {len(df)} samples, Kruskal-Wallis p = {kwp}, "
                  f"higher than the rest (FDR < 0.05): {', '.join(sig.celltype) if len(sig) else 'none'}")
        print(f"-> {out}")


if __name__ == "__main__":
    main()
