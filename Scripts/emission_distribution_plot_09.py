#!/usr/bin/env python3
"""Distribution of the HMM input, pooled and within HMM states: Gaussian (Normal) vs Laplace.

For every gene:
  1. the IG matrix (all samples x bins) is scaled exactly as for the HMMs
     (--scaling zscore: per-sample z-score + abs; global_robust: median / MAD + abs)
  2. exact-zero raw IG values are removed (a point mass at zero)
  3. the state of every bin is taken from the cleaned labels of a reference model
     (--label-model, default gaussian, so the comparison cannot favour the Laplace by construction)
  4. per state: excess kurtosis (Normal 0, Laplace 3) and maximum-likelihood fits of a
     Normal (mean, SD) and a Laplace (median, mean absolute deviation) distribution;
     dAIC per value = (AIC_Laplace - AIC_Normal) / n  (both 2 parameters; < 0: Laplace fits better)
     States with fewer than 50 values are not fitted.

Figure (one page):
  A   example gene, all states pooled: histogram of the scaled |IG| (log y)
  B*  example gene, one panel per state: histogram with the fitted Normal and Laplace (log y)
  C   all genes: excess kurtosis per state (box plot; reference lines Normal 0 and Laplace 3)
  D   all genes: dAIC per value per state (violin) and % of genes where the Laplace fits better
The example gene (--example-gene) defaults to the representative gene: the one whose
top-state dAIC is closest to the median over all genes.

Output (in --out):
  per_gene_state_stats.csv   gene x state: n, mean, SD, skewness, excess kurtosis, Normal and
                             Laplace parameters, log-likelihoods, AICs, dAIC per value
  summary_by_state.csv       median kurtosis, median dAIC, % of genes where the Laplace fits better
  emission_distribution.png / .pdf
  failed_genes.csv           genes that could not be processed

Example:
  python emission_distribution_plot_09.py --results hmm_results --ig-dir cnn_results \
      --genes genes_high_intermediate.txt --n-states 4 --out emission_4state --n-workers 16
  # redraw only (e.g. with another example gene), from the saved table:
  python emission_distribution_plot_09.py ... --out emission_4state --replot --example-gene ENSG00000119535
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from featureseg.io import DEFAULT_PATTERN, find_matrix, read_attribution_matrix, read_id_list
from featureseg.model import STATE_NAMES
from featureseg.preprocess import scale_matrix

INK, INK2, GRID, HIST = "#0b0b0b", "#52514e", "#e6e5e1", "#c9c8c3"
NCOL, LCOL, BOX = "#3987e5", "#c2410c", "#f3d4c3"
N_HIST_BINS = 120


def fit_normal(x):
    mu, sd = float(np.mean(x)), float(np.std(x))
    sd = max(sd, 1e-12)
    return mu, sd, float(np.sum(stats.norm.logpdf(x, mu, sd)))


def fit_laplace(x):
    loc = float(np.median(x))
    b = max(float(np.mean(np.abs(x - loc))), 1e-12)
    return loc, b, float(np.sum(stats.laplace.logpdf(x, loc, b)))


def one_gene(job):
    gene, results, ig_dir, pattern, model, k, scaling = job
    try:
        lp = results / gene / f"{model}_{scaling}_{k}state" / "per_sample_labels.csv.gz"
        if not lp.exists():
            return {"gene_id": gene, "error": f"no {model} {scaling} {k}-state labels in {results}"}
        raw = read_attribution_matrix(find_matrix(gene, ig_dir, pattern))
        X, _, _ = scale_matrix(raw, scaling)
        vals = np.asarray(X, float).reshape(raw.shape)
        lab = pd.read_csv(lp, index_col=0)
        lab.index = lab.index.astype(str).str.strip()
        lab = lab.reindex(raw.index).to_numpy(dtype=object)
        if lab.shape != vals.shape:
            return {"gene_id": gene, "error": f"label shape {lab.shape} != IG shape {vals.shape}"}
        keep = (raw.to_numpy(dtype=float) != 0) & np.isfinite(vals)
        return summarise(gene, vals, lab, keep, k)
    except Exception as e:
        return {"gene_id": gene, "error": f"{type(e).__name__}: {e}"}


def summarise(gene, vals, lab, keep, k):
    rows, hists = [], {}
    pooled = vals[keep]
    frac_zero = 1 - keep.mean()
    hi = float(np.quantile(pooled, 0.9995)) if pooled.size else 1.0
    edges = np.linspace(0, max(hi, 1e-9), N_HIST_BINS + 1)
    hists["pooled"] = (np.histogram(pooled, edges, density=True)[0], edges)
    for st in STATE_NAMES[k]:
        x = vals[keep & (lab == st)]
        r = {"gene_id": gene, "state": st, "n": int(x.size), "frac_exact_zero_removed": float(frac_zero)}
        if x.size >= 50:
            mu, sd, lln = fit_normal(x)
            loc, b, lll = fit_laplace(x)
            r.update(mean=mu, sd=sd, excess_kurtosis=float(stats.kurtosis(x)), skewness=float(stats.skew(x)),
                     normal_mu=mu, normal_sd=sd, laplace_loc=loc, laplace_b=b, ll_normal=lln, ll_laplace=lll,
                     aic_normal=4 - 2 * lln, aic_laplace=4 - 2 * lll,
                     daic_per_value=((4 - 2 * lll) - (4 - 2 * lln)) / x.size)
            hs = float(np.quantile(x, 0.9995))
            e = np.linspace(float(x.min()), max(hs, float(x.min()) + 1e-9), N_HIST_BINS + 1)
            hists[st] = (np.histogram(x, e, density=True)[0], e, (mu, sd), (loc, b))
        rows.append(r)
    pooled_stats = {"skewness": float(stats.skew(pooled)) if pooled.size else np.nan,
                    "excess_kurtosis": float(stats.kurtosis(pooled)) if pooled.size else np.nan,
                    "frac_zero": float(frac_zero)}
    return {"gene_id": gene, "rows": rows, "hists": hists, "pooled": pooled_stats}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis="y", color=GRID)
    ax.tick_params(labelsize=8)


def make_figure(df, ex, k, scaling, model, n_genes, out):
    states = STATE_NAMES[k]
    ncol = len(states) + 1
    fig = plt.figure(figsize=(3.75 * ncol, 8.4))
    gs = fig.add_gridspec(2, ncol, hspace=0.45, wspace=0.32)
    xlab = "scaled |IG| (" + ("per-sample z-score" if scaling == "zscore" else "robust global") + ")"

    ax = fig.add_subplot(gs[0, 0])
    h, e = ex["hists"]["pooled"]
    ax.stairs(h, e, fill=True, color=HIST)
    ax.set_yscale("log")
    pos = h[h > 0]
    if pos.size:
        ax.set_ylim(pos.min() / 2, pos.max() * 3)
    p = ex["pooled"]
    ax.text(0.97, 0.97, f"all states pooled\nskewness = {p['skewness']:.1f}\nexcess kurtosis = {p['excess_kurtosis']:.1f}"
                        f"\n(exact zeros removed: {p['frac_zero']:.0%})",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK2)
    ax.set_title("A  Example gene, all states", loc="left", fontsize=10)
    ax.set_xlabel(xlab, fontsize=8.5)
    ax.set_ylabel("density (log)", fontsize=9)
    _style(ax)

    for i, st in enumerate(states):
        ax = fig.add_subplot(gs[0, i + 1])
        ax.set_title(f"B{i + 1}  Example gene, state: {st}", loc="left", fontsize=10)
        if st not in ex["hists"]:
            ax.text(0.5, 0.5, "too few values", ha="center", transform=ax.transAxes, color=INK2)
            continue
        h, e, (mu, sd), (loc, b) = ex["hists"][st]
        ax.stairs(h, e, fill=True, color=HIST, label="data")
        xx = np.linspace(e[0], e[-1], 500)
        ax.plot(xx, stats.norm.pdf(xx, mu, sd), color=NCOL, lw=1.8, label="Normal fit")
        ax.plot(xx, stats.laplace.pdf(xx, loc, b), color=LCOL, lw=1.8, label="Laplace fit")
        ax.set_yscale("log")
        pos = h[h > 0]
        if pos.size:
            ax.set_ylim(pos.min() / 2, pos.max() * 3)
        r = df[(df.gene_id == ex["gene_id"]) & (df.state == st)].iloc[0]
        ax.text(0.97, 0.97, f"excess kurtosis = {r.excess_kurtosis:.1f}\ndAIC/value = {r.daic_per_value:+.3f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK2)
        ax.set_xlabel("scaled |IG|", fontsize=8.5)
        if i == 0:
            ax.legend(frameon=False, fontsize=8, loc="lower left")
        _style(ax)

    half = ncol // 2
    ax = fig.add_subplot(gs[1, 0:half])
    kd = [df[df.state == s].excess_kurtosis.to_numpy(dtype=float) for s in states]
    kd = [d[np.isfinite(d)] for d in kd]
    bp = ax.boxplot(kd, widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color=INK))
    for bx in bp["boxes"]:
        bx.set_facecolor(BOX)
        bx.set_edgecolor(INK2)
    ax.axhline(0, color=NCOL, ls="--", lw=1.3)
    ax.axhline(3, color=LCOL, ls="--", lw=1.3)
    xr = len(states) + 0.45
    ax.set_yscale("symlog", linthresh=1)  # background states reach > 100, active states ~5-10
    ax.text(xr, 0.15, "Normal (0)", color=NCOL, fontsize=8.5, va="bottom")
    ax.text(xr, 3.4, "Laplace (3)", color=LCOL, fontsize=8.5, va="bottom")
    ax.set_xticks(range(1, len(states) + 1))
    ax.set_xticklabels(states, fontsize=8.5)
    ax.set_xlim(0.5, len(states) + 1.1)
    ax.set_ylabel("excess kurtosis per gene (symlog)", fontsize=9)
    ax.set_title(f"C  Excess kurtosis within states, {n_genes:,} genes", loc="left", fontsize=10)
    _style(ax)

    ax = fig.add_subplot(gs[1, half:ncol])
    dd = [df[df.state == s].daic_per_value.to_numpy(dtype=float) for s in states]
    dd = [d[np.isfinite(d)] for d in dd]
    parts = ax.violinplot([d if d.size else [np.nan] for d in dd], showmedians=True, showextrema=False, widths=0.7)
    for bdy in parts["bodies"]:
        bdy.set_facecolor(BOX)
        bdy.set_edgecolor(INK2)
        bdy.set_alpha(1)
    parts["cmedians"].set_color(INK)
    ax.axhline(0, color=INK, lw=0.9)
    allv = np.concatenate([d for d in dd if d.size])
    lo, hi = min(np.nanquantile(allv, 0.005), 0.0), max(np.nanquantile(allv, 0.995), 0.0)
    span = (hi - lo) or 1.0
    ax.set_ylim(lo - 0.05 * span, hi + 0.25 * span)
    for i, d in enumerate(dd):
        if d.size:
            ax.text(i + 1, hi + 0.12 * span, f"{100 * np.mean(d < 0):.0f}% of genes:\nLaplace fits better",
                    ha="center", fontsize=8, color=LCOL)
    ax.set_xticks(range(1, len(states) + 1))
    ax.set_xticklabels(states, fontsize=8.5)
    ax.set_ylabel("dAIC per value (Laplace - Normal)", fontsize=9)
    ax.set_title(f"D  Laplace vs Normal fit within states, {n_genes:,} genes", loc="left", fontsize=10)
    _style(ax)

    fig.suptitle("Distribution of the attribution signal, pooled and within HMM states", x=0.01, ha="left",
                 fontsize=12.5, y=0.995)
    fig.text(0.01, 0.955, f"{'Per-sample z-score' if scaling == 'zscore' else 'Robust global scaling'}; states = "
                          f"{model.capitalize()} {k}-state HMM labels; exact-zero bins removed. "
                          f"A-B: example gene {ex['gene_id']}; C-D: all {n_genes:,} genes",
             fontsize=9, color=INK2)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.9, bottom=0.07)
    fig.savefig(out / "emission_distribution.png", dpi=150)
    fig.savefig(out / "emission_distribution.pdf")
    plt.close(fig)


def representative(df, top):
    h = df[df.state == top].replace([np.inf, -np.inf], np.nan).dropna(subset=["daic_per_value"])
    return h.iloc[(h.daic_per_value - h.daic_per_value.median()).abs().argsort().iloc[0]].gene_id


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, required=True, help="output folder of 'featureseg fit'")
    p.add_argument("--ig-dir", type=Path, nargs="+", required=True, help="folder(s) with the IG matrices")
    p.add_argument("--pattern", default=DEFAULT_PATTERN)
    p.add_argument("--genes", type=Path, required=True, help="gene IDs, one per line")
    p.add_argument("--n-states", type=int, choices=[3, 4], default=3)
    p.add_argument("--label-model", choices=["gaussian", "laplace"], default="gaussian",
                   help="model whose labels define the states (default gaussian)")
    p.add_argument("--scaling", choices=["zscore", "global_robust"], default="zscore")
    p.add_argument("--example-gene", help="default: representative gene (median top-state dAIC)")
    p.add_argument("--replot", action="store_true",
                   help="redraw the figure from the saved per_gene_state_stats.csv (only the example gene is re-read)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-workers", type=int, default=8)
    a = p.parse_args()

    genes = read_id_list(a.genes)
    a.out.mkdir(parents=True, exist_ok=True)
    top = STATE_NAMES[a.n_states][-1]
    job = lambda g: (g, a.results, a.ig_dir, a.pattern, a.label_model, a.n_states, a.scaling)
    print(f"{len(genes)} genes | labels: {a.label_model} {a.n_states}-state {a.scaling} -> {a.out}", flush=True)

    if a.replot and (a.out / "per_gene_state_stats.csv").exists():
        df = pd.read_csv(a.out / "per_gene_state_stats.csv")
        exg = a.example_gene if a.example_gene in set(df.gene_id) else representative(df, top)
        r = one_gene(job(exg))
        if "error" in r:
            raise SystemExit(f"example gene {exg} failed: {r['error']}")
        make_figure(df, r, a.n_states, a.scaling, a.label_model, df.gene_id.nunique(), a.out)
        print(f"replotted, example gene {exg} -> {a.out / 'emission_distribution.png'}")
        return

    res, fails = {}, []
    with ProcessPoolExecutor(max(1, a.n_workers)) as ex:
        futs = [ex.submit(one_gene, job(g)) for g in genes]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if "error" in r:
                fails.append({"gene_id": r["gene_id"], "error": r["error"]})
            else:
                res[r["gene_id"]] = r
            if i % 100 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} genes ({len(fails)} failed)", flush=True)
    if fails:
        pd.DataFrame(fails).to_csv(a.out / "failed_genes.csv", index=False)
    if not res:
        raise SystemExit("no gene could be processed, see failed_genes.csv")

    df = pd.DataFrame([row for r in res.values() for row in r["rows"]])
    df.to_csv(a.out / "per_gene_state_stats.csv", index=False)
    summ = df.groupby("state", sort=False).agg(
        n_genes=("gene_id", "nunique"), median_kurtosis=("excess_kurtosis", "median"),
        median_daic_per_value=("daic_per_value", "median"),
        pct_genes_laplace_better=("daic_per_value", lambda s: 100 * np.mean(s.dropna() < 0))).reset_index()
    summ.to_csv(a.out / "summary_by_state.csv", index=False)

    if a.example_gene and a.example_gene not in res:
        print(f"example gene {a.example_gene} was not processed; using the representative gene")
    exg = a.example_gene if a.example_gene in res else representative(df, top)
    make_figure(df, res[exg], a.n_states, a.scaling, a.label_model, len(res), a.out)
    print(summ.round(3).to_string(index=False))
    print(f"example gene {exg}; {len(fails)} genes failed -> {a.out / 'emission_distribution.png'}")


if __name__ == "__main__":
    main()
