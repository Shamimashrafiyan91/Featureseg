"""Command-line interface.

  featureseg fit        fit and decode HMMs for one or more genes
  featureseg consensus  consensus regions for a group of samples with a fitted model
  featureseg summarize  model selection across genes (share of genes per best model)
"""
import argparse
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .io import DEFAULT_PATTERN, find_matrix, gene_id_from_path, read_id_list
from .pipeline import Settings, group_consensus, run_gene


def _fit_one(job):
    path, gene, out, settings = job
    try:
        run_gene(path, gene, out, settings, log=lambda msg: print(msg, flush=True))
        return gene, None
    except Exception as e:  # keep going with the other genes
        return gene, f"{e}\n{traceback.format_exc()}"


def cmd_fit(a):
    jobs = []
    if a.input:
        jobs = [(Path(p), gene_id_from_path(p, a.pattern)) for p in a.input]
    else:
        if not a.gene_list or not a.input_dir:
            sys.exit("give --input FILE(s), or --input-dir together with --gene-list")
        for g in read_id_list(a.gene_list):
            try:
                jobs.append((find_matrix(g, a.input_dir, a.pattern), g))
            except FileNotFoundError as e:
                print(f"[{g}] skipped: {e}", flush=True)
    s = Settings(states=a.states, emissions=a.emissions, scalings=a.scalings, random_state=a.seed,
                 laplace_restarts=a.laplace_restarts, gaussian_restarts=a.gaussian_restarts, scale_prior=a.scale_prior, min_scale=a.min_scale,
                 gap=a.gap, min_len=a.min_len, consensus_threshold=a.consensus_threshold,
                 overwrite=a.overwrite)
    print(f"{len(jobs)} gene(s) -> {a.out} | states {a.states} | {a.emissions} | {a.scalings}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(p, g, a.out, s) for p, g in jobs]
    failed = []
    if a.n_workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(a.n_workers) as ex:
            for fut in as_completed([ex.submit(_fit_one, j) for j in jobs]):
                g, err = fut.result()
                if err:
                    failed.append((g, err))
                    print(f"[{g}] FAILED: {err.splitlines()[0]}", flush=True)
    else:
        for j in jobs:
            g, err = _fit_one(j)
            if err:
                failed.append((g, err))
                print(f"[{g}] FAILED: {err.splitlines()[0]}", flush=True)
    if failed:
        pd.DataFrame(failed, columns=["gene", "error"]).to_csv(a.out / "failed_genes.csv", index=False)
    print(f"done: {len(jobs) - len(failed)} ok, {len(failed)} failed", flush=True)
    return 1 if failed else 0


def cmd_consensus(a):
    samples = read_id_list(a.samples) if a.samples else None
    regs = group_consensus(a.input, a.model_dir, samples, a.out, a.threshold, a.gap, a.min_len, a.emission)
    print(f"{len(regs)} regions -> {a.out}")
    return 0


def cmd_summarize(a):
    tabs = [pd.read_csv(p) for p in Path(a.results).glob("*/model_comparison.csv")]
    if not tabs:
        sys.exit(f"no model_comparison.csv found under {a.results}")
    df = pd.concat(tabs, ignore_index=True)
    out = []
    for crit in ("bic", "aic"):
        best = df.loc[df.groupby(["gene", "scaling"])[crit].idxmin()]
        share = (best.groupby("scaling").model.value_counts(normalize=True) * 100).rename("pct_genes")
        out.append(share.reset_index().assign(criterion=crit.upper()))
    res = pd.concat(out, ignore_index=True)
    res["model"] = res.model.str.replace(r"_(zscore|global_robust)_", "_", regex=True)
    res.to_csv(Path(a.results) / "model_selection_summary.csv", index=False)
    print(f"{df.gene.nunique()} genes\n" + res.round(1).to_string(index=False))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="featureseg", description="HMM segmentation of feature attributions.")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fit", help="fit and decode HMMs per gene")
    f.add_argument("--input", type=Path, nargs="+", help="attribution matrix CSV file(s), one per gene")
    f.add_argument("--input-dir", type=Path, nargs="+", help="folder(s) with matrices (used with --gene-list)")
    f.add_argument("--gene-list", type=Path, help="gene IDs, one per line")
    f.add_argument("--pattern", default=DEFAULT_PATTERN, help=f"matrix file name (default {DEFAULT_PATTERN})")
    f.add_argument("--out", type=Path, required=True, help="output folder")
    f.add_argument("--states", type=int, nargs="+", default=[2, 3, 4], choices=[2, 3, 4])
    f.add_argument("--emissions", nargs="+", default=["gaussian", "laplace"], choices=["gaussian", "laplace"])
    f.add_argument("--scalings", nargs="+", default=["zscore", "global_robust"], choices=["zscore", "global_robust"])
    f.add_argument("--seed", type=int, default=42)
    f.add_argument("--laplace-restarts", type=int, default=3, help="fits per Laplace model, best kept (default 3)")
    f.add_argument("--gaussian-restarts", type=int, default=1, help="fits per Gaussian model, best kept (default 1)")
    f.add_argument("--scale-prior", type=float, default=0.01, help="additive prior on the Laplace scale (default 0.01)")
    f.add_argument("--min-scale", type=float, default=0.0, help="hard floor on the Laplace scale (default 0 = none)")
    f.add_argument("--gap", type=int, default=5, help="fill gaps of at most this many bins (default 5)")
    f.add_argument("--min-len", type=int, default=3, help="remove stretches shorter than this (default 3)")
    f.add_argument("--consensus-threshold", type=float, default=0.7)
    f.add_argument("--n-workers", type=int, default=1, help="genes fitted in parallel")
    f.add_argument("--overwrite", action="store_true", help="refit models that already exist")
    f.set_defaults(func=cmd_fit)

    c = sub.add_parser("consensus", help="consensus regions for a sample group")
    c.add_argument("--input", type=Path, required=True, help="attribution matrix of the gene")
    c.add_argument("--model-dir", type=Path, required=True, help="e.g. results/<gene>/laplace_zscore_4state")
    c.add_argument("--samples", type=Path, help="sample IDs, one per line (default: all samples)")
    c.add_argument("--out", type=Path, required=True, help="output BED file")
    c.add_argument("--threshold", type=float, default=0.7)
    c.add_argument("--gap", type=int, default=5)
    c.add_argument("--min-len", type=int, default=3)
    c.add_argument("--emission", choices=["gaussian", "laplace"],
                   help="only needed for model.json files from the original analysis scripts")
    c.set_defaults(func=cmd_consensus)

    m = sub.add_parser("summarize", help="share of genes per best model (BIC and AIC)")
    m.add_argument("--results", type=Path, required=True, help="output folder of 'featureseg fit'")
    m.set_defaults(func=cmd_summarize)

    a = p.parse_args(argv)
    if a.cmd == "fit" and a.n_workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
