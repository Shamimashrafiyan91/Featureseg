#!/usr/bin/env python3
"""Genome tracks of one or more genes: H3K27ac, IG and the 2-, 3- and 4-state segmentations.

One PDF per gene and emission (Gaussian, Laplace) with the 2-, 3- and 4-state
models of that emission; one page per scaling (z-score, then global robust).
With --target-celltype, each scaling gets three pages: the target cell type,
all other samples, and a comparison page.

Rows of a group page (over the samples of that page):
  1  H3K27ac          mean raw signal per bin
  2  IG value         mean scaled IG value per bin (exactly the HMM input)
  3  samples per state (4-state)  % of samples in background_1 / background_2 / low_active / high_active
  4  4-state regions  most common 4-state label per bin
  5  samples per state (3-state)  % of samples in background / low_active / high_active
  6  3-state regions  most common 3-state label per bin
  7  2-state regions  most common 2-state label per bin

Comparison page (target vs all other samples):
  1  H3K27ac          target (orange) and other samples (blue), mean per bin
  2  IG value         the same for the scaled IG values
  3  high_active difference (4-state)  % of target samples in high_active minus
                      % of other samples in high_active, per bin (-100 .. +100)
  4  high_active difference (3-state)

Splitting by cell type matters: with all samples, a region present in only one
cell type can be outvoted by the majority and look like background.

Genes are given as Ensembl IDs, or as symbols together with --gene-names.

Output: <out>/<gene>[_<symbol>]_<emission>_tracks<suffix>.pdf

Example:
  python 07_plot_tracks.py --genes CD3D --gene-names gene_names.csv --results hmm_results --ig-dir cnn_results \
      --activity-dir binned_activity --metadata sample_metadata.csv --target-celltype "T cell" --out tracks
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch

from featureseg.io import DEFAULT_PATTERN, find_matrix, read_attribution_matrix
from featureseg.preprocess import scale_matrix
from featureseg.regions import parse_bins

BG, LOW, HIGH = "background", "low_active", "high_active"
BG1, BG2 = "background_1", "background_2"
STATE_COL = {BG: "#cde2fb", LOW: "#5598e7", HIGH: "#104281", "active": "#104281", BG1: "#e4e3df", BG2: "#cde2fb"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
H3K27AC_COL, IG_COL = "#52514e", "#7a7974"
DIFF_POS, DIFF_NEG = "#eb6834", "#7a7974"
TARGET_COL, OTHER_COL = "#eb6834", "#2a78d6"
DIST_LABEL = {"gaussian": "Gaussian", "laplace": "Laplace"}
SCALING_LABEL = {"zscore": "per-sample z-score + abs", "global_robust": "robust global scale + abs"}
BIN_NAME = re.compile(r"^.+?[-:]\d+-\d+$")


# ----------------------------------------------------------------------------- input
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


def read_labels(path, samples):
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str).str.strip()
    return df.reindex(samples).to_numpy(dtype=object)


def read_activity(path, samples, n_bins):
    """Binned H3K27ac (bin columns only), rows in the order of `samples`; None if not available."""
    if path is None or not path.exists():
        print(f"no H3K27ac file at {path}; row 1 left empty")
        return None
    df = pd.read_csv(path, sep=None, engine="python", index_col=0)
    df.index = df.index.astype(str).str.strip()
    df = df[[c for c in df.columns if BIN_NAME.match(str(c).strip())]].apply(pd.to_numeric, errors="coerce")
    if df.shape[1] != n_bins:
        print(f"H3K27ac has {df.shape[1]} bins vs IG {n_bins}; row 1 left empty")
        return None
    return df.reindex(samples).to_numpy(dtype=float)


# ----------------------------------------------------------------------------- summaries
def state_fractions(labels, states):
    """(n_states, n_bins): fraction of samples in each state per bin."""
    return np.vstack([(labels == s).mean(axis=0) for s in states])


def majority(fracs, states):
    return np.asarray(states, dtype=object)[np.argmax(fracs, axis=0)]


def runs(labels):
    """[(label, start, end_exclusive)] of consecutive equal labels."""
    out, start = [], 0
    if len(labels) == 0:
        return out
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            out.append((labels[start], start, i))
            start = i
    return out


# ----------------------------------------------------------------------------- drawing
def draw_regions(ax, x_left, width, labels, colors, label_text):
    for lab, s, e in runs(labels):
        ax.broken_barh([(x_left[s], x_left[e - 1] + width - x_left[s])], (0, 1),
                       facecolors=colors[lab], edgecolor="none")
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_ylabel(label_text, rotation=0, ha="right", va="center", fontsize=9)
    ax.grid(False)


def stacked_states(ax, x_mb, fracs, states, label_text):
    """Stacked % of samples per state per bin (lowest state at the bottom)."""
    bottom = np.zeros_like(x_mb, dtype=float)
    for st, fr in zip(states, fracs):
        ax.fill_between(x_mb, bottom * 100, (bottom + fr) * 100, step="mid", color=STATE_COL[st], linewidth=0)
        bottom = bottom + fr
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels([f"{v}%" for v in [0, 20, 40, 60, 80, 100]], fontsize=8)
    ax.set_ylabel(label_text, rotation=0, ha="right", va="center", fontsize=9)
    ax.set_axisbelow(False)
    ax.grid(True, axis="y", color="white", linewidth=0.9)
    ax.grid(False, axis="x")
    ax.spines[["top", "right"]].set_visible(False)


def diff_track(ax, x_mb, diff, label_text, target_name):
    ax.fill_between(x_mb, 0, diff, where=diff > 0, step="mid", color=DIFF_POS, linewidth=0, interpolate=False)
    ax.fill_between(x_mb, 0, diff, where=diff < 0, step="mid", color=DIFF_NEG, linewidth=0, interpolate=False)
    ax.axhline(0, color=INK, linewidth=0.7)
    ax.set_ylim(-100, 100)
    ax.set_yticks([-100, 0, 100])
    ax.set_yticklabels(["-100", "0", "+100"], fontsize=8)
    ax.set_ylabel(label_text, rotation=0, ha="right", va="center", fontsize=9)
    ax.grid(True, axis="y", color=GRID)
    ax.grid(False, axis="x")
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.003, 0.97, f"above 0: high more often in {target_name}", transform=ax.transAxes,
            ha="left", va="top", fontsize=7, color=DIFF_POS)
    ax.text(0.003, 0.03, f"below 0: high more often in non-{target_name}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=7, color=INK2)


def not_available(ax, text):
    ax.set_yticks([])
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=INK2, fontsize=9)


def plot_page(pdf, title, subtitle, x_mb, width_mb, h3k, ig_mean, fr3, fr4, maj3, maj4, maj2, xlim):
    fig, axes = plt.subplots(7, 1, figsize=(13, 10.6), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.5, 1.9, 1.3, 0.5, 1.3, 0.5, 0.5], hspace=0.16))
    x_left = x_mb - width_mb / 2

    ax = axes[0]
    if h3k is None:
        ax.text(0.5, 0.5, "H3K27ac file not available", transform=ax.transAxes, ha="center", color=INK2)
    else:
        ax.fill_between(x_mb, 0, h3k, step="mid", color=H3K27AC_COL, linewidth=0)
    ax.set_ylabel("H3K27ac\n(raw, mean)", rotation=0, ha="right", va="center", fontsize=9)

    ax = axes[1]
    ax.fill_between(x_mb, 0, ig_mean, step="mid", color=IG_COL, linewidth=0)
    ax.set_ylabel("IG value\n(preprocessed,\nmean per bin)", rotation=0, ha="right", va="center", fontsize=9)

    if fr4 is not None:
        stacked_states(axes[2], x_mb, fr4, [BG1, BG2, LOW, HIGH], "samples\nper state\n(4-state)")
        draw_regions(axes[3], x_left, width_mb, maj4, STATE_COL, "4-state\nregions")
    else:
        axes[2].set_ylabel("samples\nper state\n(4-state)", rotation=0, ha="right", va="center", fontsize=9)
        not_available(axes[2], "4-state model not available")
        axes[2].spines[["top", "right"]].set_visible(False)
        draw_regions(axes[3], x_left, width_mb, np.array([], dtype=object), STATE_COL, "4-state\nregions")
        not_available(axes[3], "4-state model not available")

    stacked_states(axes[4], x_mb, fr3, [BG, LOW, HIGH], "samples\nper state\n(3-state)")
    draw_regions(axes[5], x_left, width_mb, maj3, STATE_COL, "3-state\nregions")
    draw_regions(axes[6], x_left, width_mb, maj2, {BG: STATE_COL[BG], "active": STATE_COL["active"]},
                 "2-state\nregions")

    for a_ in axes[:2]:
        a_.grid(True, axis="y", color=GRID)
        a_.grid(False, axis="x")
        a_.spines[["top", "right"]].set_visible(False)
    for a_ in (axes[3], axes[5], axes[6]):
        for sp in ["top", "right", "left"]:
            a_.spines[sp].set_visible(False)
    axes[-1].set_xlim(*(xlim if xlim else (x_left[0], x_left[-1] + width_mb)))
    axes[-1].set_xlabel("genomic position (Mb)")

    handles = [Patch(color=STATE_COL[BG1], label="background_1 (4-state)"),
               Patch(color=STATE_COL[BG], label="background / background_2 (4-state)"),
               Patch(color=STATE_COL[LOW], label="low_active"),
               Patch(color=STATE_COL[HIGH], label="high_active / active (2-state)")]
    fig.legend(handles=handles, loc="upper right", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.98, 1.0))
    fig.text(0.06, 0.978, title, fontsize=12, ha="left", va="top", color=INK)
    fig.text(0.06, 0.952, subtitle, fontsize=9, ha="left", va="top", color=INK2)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.925, bottom=0.05)
    pdf.savefig(fig)
    plt.close(fig)


def plot_compare_page(pdf, title, subtitle, x_mb, width_mb, h3k_t, h3k_o, ig_t, ig_o, diff4, diff3,
                      target_name, n_t, n_o, xlim):
    fig, axes = plt.subplots(4, 1, figsize=(13, 8.2), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.5, 1.7, 1.2, 1.2], hspace=0.2))
    x_left = x_mb - width_mb / 2
    lt, lo = f"{target_name} (n={n_t})", f"non-{target_name} (n={n_o})"

    ax = axes[0]
    if h3k_t is None:
        not_available(ax, "H3K27ac file not available")
    else:
        ax.step(x_mb, h3k_o, where="mid", color=OTHER_COL, linewidth=0.9, label=lo)
        ax.step(x_mb, h3k_t, where="mid", color=TARGET_COL, linewidth=0.9, label=lt)
        ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.set_ylabel("H3K27ac\n(raw, mean)", rotation=0, ha="right", va="center", fontsize=9)

    ax = axes[1]
    ax.step(x_mb, ig_o, where="mid", color=OTHER_COL, linewidth=0.9, label=lo)
    ax.step(x_mb, ig_t, where="mid", color=TARGET_COL, linewidth=0.9, label=lt)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.set_ylabel("IG value\n(preprocessed,\nmean per bin)", rotation=0, ha="right", va="center", fontsize=9)
    for a_ in axes[:2]:
        a_.grid(True, axis="y", color=GRID)
        a_.grid(False, axis="x")
        a_.spines[["top", "right"]].set_visible(False)

    for ax, diff, k in [(axes[2], diff4, 4), (axes[3], diff3, 3)]:
        lab = f"high_active\ndifference\n({k}-state)"
        if diff is None:
            ax.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=9)
            not_available(ax, f"{k}-state model not available")
            ax.spines[["top", "right"]].set_visible(False)
        else:
            diff_track(ax, x_mb, diff, lab, target_name)

    axes[-1].set_xlim(*(xlim if xlim else (x_left[0], x_left[-1] + width_mb)))
    axes[-1].set_xlabel("genomic position (Mb)")
    fig.text(0.06, 0.975, title, fontsize=12, ha="left", va="top", color=INK)
    fig.text(0.06, 0.945, subtitle, fontsize=9, ha="left", va="top", color=INK2)
    fig.text(0.06, 0.92, "high_active difference = % of target samples in high_active  minus  "
                         "% of non-target samples in high_active, per 100 bp bin (-100 .. +100)",
             fontsize=8.5, ha="left", va="top", color=INK2)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.89, bottom=0.07)
    pdf.savefig(fig)
    plt.close(fig)


# ----------------------------------------------------------------------------- one gene
def plot_gene(gene, symbol, a, celltypes):
    raw = read_attribution_matrix(find_matrix(gene, a.ig_dir, a.pattern))
    samples = raw.index.to_numpy()
    n_bins = raw.shape[1]
    bins = parse_bins(raw.columns)
    starts = np.array([b["start"] for b in bins], dtype=float)
    ends = np.array([b["end"] for b in bins], dtype=float)
    if np.all(starts == 0):  # unparsable bin names: plot in bin units
        starts, ends = np.arange(n_bins, dtype=float) * 100, np.arange(1, n_bins + 1, dtype=float) * 100
    x_mb = (starts + ends) / 2 / 1e6
    width_mb = float(np.median(ends - starts)) / 1e6
    chrom = bins[0]["chrom"] or "?"

    groups = [(np.ones(len(samples), bool), "all samples")]
    ct_name = a.target_celltype
    if ct_name and celltypes is not None:
        target = celltypes.reindex(samples).fillna("").str.lower().to_numpy() == ct_name.lower()
        if target.any():
            groups = [(target, f"{ct_name} samples"), (~target, f"non-{ct_name} samples")]
        else:
            print(f"[{gene}] no sample of cell type {ct_name!r}; one page per scaling over all samples")
    act_path = a.activity_dir / a.activity_pattern.format(gene=gene) if a.activity_dir else None
    A = read_activity(act_path, samples, n_bins)
    name = f"{gene}_{symbol}" if symbol else gene
    label = f"{symbol} ({gene})" if symbol else gene

    a.out.mkdir(parents=True, exist_ok=True)
    for dist in a.emissions:
        pages = []
        for scaling in a.scalings:
            path = lambda k: a.results / gene / f"{dist}_{scaling}_{k}state" / "per_sample_labels.csv.gz"
            lab3 = read_labels(path(3), samples)
            if lab3 is None:
                print(f"[{gene}] no {dist} {scaling} 3-state labels; page skipped")
                continue
            lab4, lab2 = read_labels(path(4), samples), read_labels(path(2), samples)
            X, _, _ = scale_matrix(raw, scaling)
            vals = X.reshape(len(samples), n_bins)

            diff3 = diff4 = None
            if len(groups) == 2:
                tm, om = groups[0][0], groups[1][0]
                diff3 = ((lab3[tm] == HIGH).mean(axis=0) - (lab3[om] == HIGH).mean(axis=0)) * 100
                if lab4 is not None:
                    diff4 = ((lab4[tm] == HIGH).mean(axis=0) - (lab4[om] == HIGH).mean(axis=0)) * 100

            for mask, desc in groups:
                fr3 = state_fractions(lab3[mask], [BG, LOW, HIGH])
                maj3 = majority(fr3, [BG, LOW, HIGH])
                fr4 = state_fractions(lab4[mask], [BG1, BG2, LOW, HIGH]) if lab4 is not None else None
                maj4 = majority(fr4, [BG1, BG2, LOW, HIGH]) if lab4 is not None else None
                maj2 = (majority(state_fractions(lab2[mask], [BG, "active"]), [BG, "active"])
                        if lab2 is not None else np.full(n_bins, BG, dtype=object))
                h3k = np.nanmean(A[mask], axis=0) if A is not None else None
                title = f"{label} - {DIST_LABEL[dist]} - {SCALING_LABEL[scaling]} - {desc}"
                subtitle = (f"{chrom}, {int(mask.sum())} samples"
                            + (f" | target cell type: {ct_name}" if len(groups) == 2 else "")
                            + (f" | 4-state: high {np.mean(maj4 == HIGH):.1%}, low {np.mean(maj4 == LOW):.1%}"
                               if maj4 is not None else " | 4-state: no model")
                            + f" | 3-state: high {np.mean(maj3 == HIGH):.1%}, low {np.mean(maj3 == LOW):.1%}"
                            + (f" | 2-state: active {np.mean(maj2 == 'active'):.1%}"
                               if lab2 is not None else " | 2-state: no model")
                            + " | % of bins")
                pages.append(("state", (title, subtitle, x_mb, width_mb, h3k, vals[mask].mean(axis=0),
                                        fr3, fr4, maj3, maj4, maj2, a.xlim)))

            if diff3 is not None:
                tm, om = groups[0][0], groups[1][0]
                pct = lambda d, thr: f"{np.mean(d > thr):.1%}"
                ct_title = f"{label} - {DIST_LABEL[dist]} - {SCALING_LABEL[scaling]} - {ct_name} vs non-{ct_name}"
                ct_sub = (f"{chrom} | {int(tm.sum())} vs {int(om.sum())} samples"
                          + (f" | 4-state: difference > +25 in {pct(diff4, 25)} of bins, < -25 in {pct(-diff4, 25)}"
                             if diff4 is not None else " | 4-state: no model")
                          + f" | 3-state: difference > +25 in {pct(diff3, 25)} of bins, < -25 in {pct(-diff3, 25)}")
                pages.append(("compare", (ct_title, ct_sub, x_mb, width_mb,
                                          np.nanmean(A[tm], axis=0) if A is not None else None,
                                          np.nanmean(A[om], axis=0) if A is not None else None,
                                          vals[tm].mean(axis=0), vals[om].mean(axis=0), diff4, diff3,
                                          ct_name, int(tm.sum()), int(om.sum()), a.xlim)))
        if not pages:
            print(f"[{gene}] {dist}: no models, no file")
            continue
        out = a.out / f"{name}_{dist}_tracks{a.suffix}.pdf"
        with PdfPages(out) as pdf:
            for kind, args_ in pages:
                (plot_page if kind == "state" else plot_compare_page)(pdf, *args_)
        print(f"[{gene}] {dist}: {len(pages)} pages -> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--genes", nargs="+", required=True, help="Ensembl IDs or gene symbols")
    p.add_argument("--gene-names", type=Path, help="table with gene_id and symbol (needed for symbols)")
    p.add_argument("--results", type=Path, required=True, help="output folder of 'featureseg fit'")
    p.add_argument("--ig-dir", type=Path, nargs="+", required=True, help="folder(s) with the IG matrices")
    p.add_argument("--pattern", default=DEFAULT_PATTERN)
    p.add_argument("--activity-dir", type=Path, help="binned H3K27ac files (row 1)")
    p.add_argument("--activity-pattern", default="{gene}_w1MB_100bs_BinnedActivity.txt.gz")
    p.add_argument("--emissions", nargs="+", default=["gaussian", "laplace"], choices=["gaussian", "laplace"])
    p.add_argument("--scalings", nargs="+", default=["zscore", "global_robust"], choices=["zscore", "global_robust"])
    p.add_argument("--metadata", type=Path, help="CSV with columns sample_id and celltype")
    p.add_argument("--target-celltype", help="split the pages into this cell type and all other samples")
    p.add_argument("--xlim", type=float, nargs=2, metavar=("START_MB", "END_MB"), help="zoom, in Mb")
    p.add_argument("--suffix", default="", help="added to every output file name")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    celltypes = None
    if a.metadata:
        meta = pd.read_csv(a.metadata, dtype=str)
        meta["sample_id"] = meta["sample_id"].str.strip()
        celltypes = meta.drop_duplicates("sample_id").set_index("sample_id")["celltype"].str.strip()
    for gene, symbol in resolve_genes(a.genes, a.gene_names):
        plot_gene(gene, symbol, a, celltypes)


if __name__ == "__main__":
    main()
