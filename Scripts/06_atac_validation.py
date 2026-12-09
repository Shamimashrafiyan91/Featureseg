#!/usr/bin/env python3
"""Enrichment of FeatureSeg consensus regions in cell-type-matched ATAC-seq peaks.

For every gene and model, the saved model decodes all samples of one cell type
(no refitting). The posterior of each state is averaged over these samples and
three region sets are built (mean posterior >= --threshold, then the 2-state
gap / minimum-length rule):
    active        2 states: active;  3 and 4 states: high_active (top state)
    background    2 and 3 states: background (lowest state);
                  4 states: background_1 + background_2
    background_1  4 states only: background_1 (lowest state)

Inside the gene's own window (100 bp bins), the bp overlap of each set with the
ATAC peaks is compared with --n-perm random non-overlapping placements of the
same regions (same lengths, same window):
    log2_enrichment = log2((overlap bp + 100) / (mean shuffled overlap bp + 100))
(one bin of pseudocount, so a set without any overlap stays finite).

Further columns per set: n_regions, region_bp, window_frac, window_peak_frac,
obs_frac and exp_frac (fraction of the set's bp covered by peaks, observed and
shuffled), enrichment (obs_frac / exp_frac), p_greater and p_less (empirical
one-sided permutation p-values), region_hit_obs and region_hit_exp (fraction of
regions with >= 1 bp peak overlap), peak_recall (fraction of the window's peak
bp covered by the set) and odds_ratio (bins in set vs rest x peak vs no peak,
+0.5 per cell; an effect size only).

Samples: either --samples (one sample ID per line) or --metadata (CSV with
columns sample_id and celltype) together with --celltype.

Peaks: BED or bigBed (bigBed needs pyBigWig). Repeated intervals are removed
and overlapping peaks merged.

Output (in --out):
  per_gene/<gene>_regions.csv          one row per model x set (written last: marks a finished gene)
  beds/<gene>/<model>__<set>.bed       the region sets
  all_genes_region_stats.csv           all finished genes
  samples_used.txt, run_info.csv, genes_skipped_missing_models.csv, failed_genes.csv

Example (consensus thresholds 0.7, 0.6 and 0.5):
  for t in 0.7 0.6 0.5; do
    python 06_atac_validation.py --results hmm_results --ig-dir cnn_results --peaks ENCFF669HDJ.bigBed \
        --metadata sample_metadata.csv --celltype "T cell" --genes genes_high_intermediate.txt \
        --threshold $t --out atac_Tcell1_thr$t --n-workers 32
  done
Plots: 06b_plot_atac_validation.py.
"""
import argparse
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from featureseg.cleanup import clean_2state
from featureseg.io import DEFAULT_PATTERN, find_matrix, read_attribution_matrix, read_id_list
from featureseg.model import FeatureSegHMM
from featureseg.preprocess import robust_global_params, scale_row
from featureseg.regions import parse_bins

ALL_MODELS = [f"{d}_{s}_{k}state" for k in (2, 3, 4) for d in ("gaussian", "laplace")
              for s in ("zscore", "global_robust")]
BIN_BP = 100
STAT_KEYS = ["obs_frac", "exp_frac", "enrichment", "log2_enrichment", "p_greater", "p_less",
             "region_hit_obs", "region_hit_exp", "peak_recall", "odds_ratio"]


def parse_model(name):
    d, rest = name.split("_", 1)
    s, k = rest.rsplit("_", 1)
    return d, s, int(k.replace("state", ""))


# ----------------------------------------------------------------------------- peaks
def load_peaks(path):
    """{chrom: (starts, ends)}: unique intervals, sorted, overlaps merged."""
    rows = []
    if str(path).lower().endswith((".bigbed", ".bb")):
        import pyBigWig
        bb = pyBigWig.open(str(path))
        for c, n in bb.chroms().items():
            rows += [(c, s, e) for s, e, _ in (bb.entries(c, 0, n) or [])]
        bb.close()
    else:
        for line in open(path):
            if line.strip() and not line.startswith(("#", "track", "browser")):
                f = line.split("\t")
                rows.append((f[0], int(f[1]), int(f[2])))
    df = pd.DataFrame(rows, columns=["chrom", "start", "end"]).drop_duplicates()
    peaks = {}
    for c, g in df.sort_values(["chrom", "start", "end"]).groupby("chrom"):
        s, e = g["start"].to_numpy(), g["end"].to_numpy()
        ms, me = [s[0]], [e[0]]
        for a, b in zip(s[1:], e[1:]):
            if a <= me[-1]:
                me[-1] = max(me[-1], b)
            else:
                ms.append(a)
                me.append(b)
        peaks[c] = (np.array(ms, dtype=np.int64), np.array(me, dtype=np.int64))
    n = sum(len(v[0]) for v in peaks.values())
    mb = sum(int((e - s).sum()) for s, e in peaks.values()) / 1e6
    print(f"peaks: {len(rows)} rows -> {len(df)} unique -> {n} after merging overlaps ({mb:.1f} Mb)", flush=True)
    return peaks


def peak_cov_per_bin(peaks, chrom, bin_starts):
    """bp of each 100 bp bin covered by a peak (0..100); bin_starts sorted."""
    s_all, e_all = peaks.get(chrom, (np.array([], np.int64), np.array([], np.int64)))
    cov = np.zeros(len(bin_starts), dtype=float)
    if len(s_all) == 0:
        return cov
    lo, hi = bin_starts[0], bin_starts[-1] + BIN_BP
    keep = (e_all > lo) & (s_all < hi)
    bin_ends = bin_starts + BIN_BP
    for s, e in zip(s_all[keep], e_all[keep]):
        i0 = np.searchsorted(bin_ends, s, side="right")
        i1 = np.searchsorted(bin_starts, e, side="left")
        for i in range(i0, i1):
            cov[i] += min(e, bin_ends[i]) - max(s, bin_starts[i])
    return np.clip(cov, 0, BIN_BP)


# ----------------------------------------------------------------------------- statistics
def runs(mask):
    m = np.concatenate([[0], mask.astype(np.int8), [0]])
    d = np.diff(m)
    return np.where(d == 1)[0], np.where(d == -1)[0]


def consensus_mask(mean_post, threshold, gap, min_len):
    lab = np.where(mean_post >= threshold, "active", "background").astype(object)
    return clean_2state(lab, gap, min_len) != "background"


def random_placements(lengths, n_bins, n_perm, rng):
    """Uniform random non-overlapping placements of regions with the given lengths (bins) in [0, n_bins)."""
    k = len(lengths)
    free = n_bins - int(lengths.sum())
    slots = np.sort(rng.integers(0, free + 1, size=(n_perm, k)), axis=1)
    order = np.argsort(rng.random((n_perm, k)), axis=1)
    L = lengths[order]
    return slots + np.cumsum(L, axis=1) - L, L


def set_stats(mask, cov, n_perm, rng):
    starts, ends = runs(mask)
    lengths = ends - starts
    n_bins = len(mask)
    region_bp = int(lengths.sum()) * BIN_BP
    peak_bp = float(cov.sum())
    r = dict(n_regions=len(starts), region_bp=region_bp, window_frac=mask.mean(),
             window_peak_frac=peak_bp / (n_bins * BIN_BP))
    if len(starts) == 0:
        r.update({k: np.nan for k in STAT_KEYS})
        return r
    ccov = np.concatenate([[0.0], np.cumsum(cov)])
    ov = ccov[ends] - ccov[starts]
    obs = ov.sum() / region_bp
    pk = cov > 0
    a, b = (mask & pk).sum() + .5, (mask & ~pk).sum() + .5
    c, d = (~mask & pk).sum() + .5, (~mask & ~pk).sum() + .5
    ps, pl = random_placements(lengths, n_bins, n_perm, rng)
    pov = ccov[ps + pl] - ccov[ps]
    perm = pov.sum(axis=1) / region_bp
    exp = perm.mean()
    r.update(obs_frac=obs, exp_frac=exp, enrichment=obs / exp if exp > 0 else np.nan,
             log2_enrichment=np.log2((ov.sum() + BIN_BP) / (pov.sum(axis=1).mean() + BIN_BP)),
             p_greater=(1 + (perm >= obs).sum()) / (n_perm + 1),
             p_less=(1 + (perm <= obs).sum()) / (n_perm + 1),
             region_hit_obs=float((ov > 0).mean()), region_hit_exp=float((pov > 0).mean()),
             peak_recall=ov.sum() / peak_bp if peak_bp > 0 else np.nan, odds_ratio=(a * d) / (b * c))
    return r


def region_posteriors(post, k):
    """Averaged posteriors (bins x K, states low -> high) -> the posterior of each region set."""
    if k == 2:
        return {"active": post[:, 1], "background": post[:, 0]}
    out = {"active": post[:, -1], "background": post[:, :-2].sum(axis=1)}
    if k == 4:
        out["background_1"] = post[:, 0]
    return out


# ----------------------------------------------------------------------------- one gene
_CTX = {}


def _init(ctx):
    _CTX.update(ctx)


def run_gene(gene):
    c = _CTX
    t0 = time.time()
    raw = read_attribution_matrix(find_matrix(gene, c["ig_dir"], c["pattern"]))
    bins = parse_bins(raw.columns)
    chroms = {b["chrom"] for b in bins}
    if len(chroms) != 1:
        raise RuntimeError(f"bins on several chromosomes: {chroms}")
    chrom = chroms.pop()
    if chrom not in c["peaks"] and "chr" + chrom in c["peaks"]:
        chrom = "chr" + chrom
    starts = np.array([b["start"] for b in bins])
    if not all(b["end"] - b["start"] == BIN_BP for b in bins):
        raise RuntimeError("not every bin is 100 bp")
    order = np.argsort(starts)
    bs = starts[order]
    cov = peak_cov_per_bin(c["peaks"], chrom, bs)

    samples = [s for s in raw.index if s in c["samples"]]
    if len(samples) < c["min_samples"]:
        raise RuntimeError(f"only {len(samples)} of the given samples in this gene's matrix")
    params = robust_global_params(raw)  # global scaling always uses the full matrix, as in fitting
    xs = {sc: {s: scale_row(raw.loc[s].to_numpy(dtype=float), sc, params if sc == "global_robust" else None)
               for s in samples} for sc in {parse_model(m)[1] for m in c["models"]}}

    seed = c["seed"] + int(gene[4:]) if gene[4:].isdigit() else c["seed"]
    bed_dir = c["out"] / "beds" / gene
    bed_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in c["models"]:
        _, sc, k = parse_model(m)
        model = FeatureSegHMM.load(c["results"] / gene / m / "model.json")
        if model.n_states != k:
            raise RuntimeError(f"{m}: model.json has {model.n_states} states")
        acc = None
        for s in samples:
            p = model.posteriors(xs[sc][s])
            acc = p if acc is None else acc + p
        post = (acc / len(samples))[order]
        for set_name, pv in region_posteriors(post, k).items():
            mask = consensus_mask(pv, c["threshold"], c["gap"], c["min_len"])
            rng = np.random.default_rng(seed)  # same random draws for every set of a gene
            rows.append(dict(gene_id=gene, chrom=chrom, model=m, set=set_name,
                             **set_stats(mask, cov, c["n_perm"], rng)))
            s_, e_ = runs(mask)
            with open(bed_dir / f"{m}__{set_name}.bed", "w") as fh:
                for a, b in zip(s_, e_):
                    fh.write(f"{chrom}\t{int(bs[a])}\t{int(bs[b - 1]) + BIN_BP}\t{set_name}\n")
    pd.DataFrame(rows).to_csv(c["out"] / "per_gene" / f"{gene}_regions.csv", index=False)
    return gene, len(samples), time.time() - t0


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, required=True, help="output folder of 'featureseg fit'")
    p.add_argument("--ig-dir", type=Path, nargs="+", required=True, help="folder(s) with the IG matrices")
    p.add_argument("--pattern", default=DEFAULT_PATTERN)
    p.add_argument("--peaks", type=Path, required=True, help="ATAC peaks, BED or bigBed")
    p.add_argument("--samples", type=Path, help="sample IDs of the cell type, one per line")
    p.add_argument("--metadata", type=Path, help="CSV with columns sample_id and celltype")
    p.add_argument("--celltype", help="cell type to take from --metadata, e.g. 'T cell'")
    p.add_argument("--genes", type=Path, help="restrict to these genes")
    p.add_argument("--models", nargs="+", default=["all"], help="model folder names, or 'all'")
    p.add_argument("--threshold", type=float, default=0.7, help="consensus threshold on the mean posterior")
    p.add_argument("--gap", type=int, default=5)
    p.add_argument("--min-len", type=int, default=3)
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--min-samples", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-workers", type=int, default=1)
    p.add_argument("--overwrite", action="store_true", help="recompute genes that are already finished")
    a = p.parse_args()

    if a.samples:
        samples = set(read_id_list(a.samples))
    elif a.metadata and a.celltype:
        meta = pd.read_csv(a.metadata, dtype=str)
        samples = set(meta.loc[meta["celltype"].str.strip() == a.celltype, "sample_id"].str.strip())
    else:
        raise SystemExit("give --samples, or --metadata together with --celltype")
    if not samples:
        raise SystemExit("no samples selected")
    models = ALL_MODELS if a.models == ["all"] else a.models

    genes = sorted(d.name for d in a.results.iterdir() if d.is_dir())
    if a.genes:
        keep = read_id_list(a.genes)
        genes = [g for g in keep if g in set(genes)]
    ok = [g for g in genes if all((a.results / g / m / "model.json").exists() for m in models)]
    skipped = sorted(set(genes) - set(ok))

    (a.out / "per_gene").mkdir(parents=True, exist_ok=True)
    (a.out / "samples_used.txt").write_text("\n".join(sorted(samples)) + "\n")
    pd.DataFrame({"gene_id": skipped}).to_csv(a.out / "genes_skipped_missing_models.csv", index=False)
    pd.DataFrame([dict(threshold=a.threshold, peaks=str(a.peaks), n_samples=len(samples), n_perm=a.n_perm,
                       seed=a.seed, gap=a.gap, min_len=a.min_len, models=" ".join(models))]).to_csv(
        a.out / "run_info.csv", index=False)
    todo = [g for g in ok if a.overwrite or not (a.out / "per_gene" / f"{g}_regions.csv").exists()]
    print(f"{len(samples)} samples, {len(ok)} genes with all models ({len(skipped)} skipped), "
          f"{len(todo)} to run, threshold {a.threshold}", flush=True)

    ctx = dict(results=a.results, ig_dir=a.ig_dir, pattern=a.pattern, peaks=load_peaks(a.peaks),
               samples=samples, models=models, threshold=a.threshold, gap=a.gap, min_len=a.min_len,
               n_perm=a.n_perm, seed=a.seed, min_samples=a.min_samples, out=a.out)
    failed = []
    with ProcessPoolExecutor(max(1, a.n_workers), initializer=_init, initargs=(ctx,)) as ex:
        futs = {ex.submit(run_gene, g): g for g in todo}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                g, ns, sec = f.result()
                print(f"[{n}/{len(todo)}] {g}: {ns} samples, {sec:.0f}s", flush=True)
            except Exception as e:
                failed.append(dict(gene_id=futs[f], error=str(e)))
                print(f"[{n}/{len(todo)}] {futs[f]} failed: {e}", flush=True)
                traceback.print_exc()
    pd.DataFrame(failed, columns=["gene_id", "error"]).to_csv(a.out / "failed_genes.csv", index=False)

    done = [a.out / "per_gene" / f"{g}_regions.csv" for g in ok]
    tabs = [pd.read_csv(f) for f in done if f.exists()]
    if tabs:
        reg = pd.concat(tabs, ignore_index=True)
        reg.to_csv(a.out / "all_genes_region_stats.csv", index=False)
        med = reg.groupby(["model", "set"]).log2_enrichment.median().unstack().reindex(models)
        print(med.round(3).to_string())
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
