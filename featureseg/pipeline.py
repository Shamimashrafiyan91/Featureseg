"""Fit, decode and summarise all requested models for one gene.

Output per gene (<out>/<gene>/):
  <emission>_<scaling>_<K>state/
      model.json                 fitted parameters (states ordered by centre)
      fit_info.json              settings, log-likelihood, AIC, BIC, label fractions
      per_sample_labels.csv.gz   samples x bins, cleaned state labels
      mean_posteriors.tsv.gz     bins x states, posterior averaged over all samples
      consensus_regions.bed      bins with mean posterior of the top state >= threshold,
                                 after the same gap / minimum-length rule (BED6)
  model_comparison.csv           LL, AIC, BIC of every model, per scaling
"""
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from .cleanup import clean, clean_2state
from .io import read_attribution_matrix
from .model import TOP_STATE, FeatureSegHMM, n_free_params, STATE_NAMES
from .preprocess import scale_matrix, scale_row, robust_global_params
from .regions import labels_to_regions, write_bed


@dataclass
class Settings:
    states: List[int] = field(default_factory=lambda: [2, 3, 4])
    emissions: List[str] = field(default_factory=lambda: ["gaussian", "laplace"])
    scalings: List[str] = field(default_factory=lambda: ["zscore", "global_robust"])
    random_state: int = 42
    laplace_restarts: int = 3
    gaussian_restarts: int = 1
    scale_prior: float = 0.01
    min_scale: float = 0.0
    gap: int = 5
    min_len: int = 3
    consensus_threshold: float = 0.7
    overwrite: bool = False


def model_name(emission: str, scaling: str, k: int) -> str:
    return f"{emission}_{scaling}_{k}state"


def consensus_regions(mean_post: pd.DataFrame, n_states: int, columns, threshold: float,
                      gap: int, min_len: int) -> list:
    """Bins whose averaged posterior of the top state is >= threshold, cleaned with the 2-state rule."""
    top = TOP_STATE[n_states]
    p = mean_post[f"posterior_{top}"].to_numpy()
    lab = clean_2state(np.where(p >= threshold, top, "background").astype(object), gap, min_len)
    return labels_to_regions(lab, columns, mean_posterior=mean_post)


def decode_samples(model: FeatureSegHMM, raw: pd.DataFrame, scaling: str, params, gap: int, min_len: int):
    """Cleaned labels (samples x bins) and mean posteriors (bins x states) for the given samples."""
    names = STATE_NAMES[model.n_states]
    labels, post_sum = {}, np.zeros((raw.shape[1], model.n_states))
    for sid, row in zip(raw.index, raw.to_numpy(dtype=float)):
        lab, post = model.decode(scale_row(row, scaling, params))
        labels[sid] = clean(lab, model.n_states, gap, min_len)
        post_sum += post
    lab_df = pd.DataFrame(labels, index=raw.columns).T
    mean_post = pd.DataFrame(post_sum / raw.shape[0], index=raw.columns,
                             columns=[f"posterior_{n}" for n in names])
    return lab_df, mean_post


def run_gene(matrix_path: Path, gene_id: str, out_dir: Path, s: Settings, log=print) -> pd.DataFrame:
    raw = read_attribution_matrix(matrix_path)
    gene_dir = Path(out_dir) / gene_id
    gene_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for scaling in s.scalings:
        X, lengths, params = scale_matrix(raw, scaling)
        for emission in s.emissions:
            for k in s.states:
                name = model_name(emission, scaling, k)
                d = gene_dir / name
                if (d / "fit_info.json").exists() and not s.overwrite:
                    info = json.load(open(d / "fit_info.json"))
                    log(f"[{gene_id}] {name}: exists, skipped")
                else:
                    d.mkdir(parents=True, exist_ok=True)
                    t0 = time.perf_counter()
                    m = FeatureSegHMM(n_states=k, emission=emission, random_state=s.random_state,
                                      n_restarts=s.laplace_restarts if emission == "laplace" else s.gaussian_restarts,
                                      scale_prior=s.scale_prior, min_scale=s.min_scale).fit(X, lengths)
                    fit_sec = time.perf_counter() - t0
                    aic, bic = m.aic_bic(X, lengths, ll=m.log_likelihood)
                    m.save(d / "model.json")

                    t0 = time.perf_counter()
                    lab_df, mean_post = decode_samples(m, raw, scaling, params, s.gap, s.min_len)
                    lab_df.to_csv(d / "per_sample_labels.csv.gz")
                    mean_post.to_csv(d / "mean_posteriors.tsv.gz", sep="\t")
                    regs = consensus_regions(mean_post, k, raw.columns, s.consensus_threshold, s.gap, s.min_len)
                    write_bed(regs, d / "consensus_regions.bed", track_name=f"{gene_id}_{name}")
                    arr = lab_df.to_numpy()
                    info = {
                        "gene": gene_id, "model": name, "emission": emission, "scaling": scaling,
                        "n_states": k, "n_samples": int(raw.shape[0]), "n_bins": int(raw.shape[1]),
                        "n_obs": int(X.shape[0]), "n_params": n_free_params(k),
                        "log_likelihood": m.log_likelihood, "aic": aic, "bic": bic,
                        "n_iter_run": m.n_iter_run, "converged": m.converged,
                        "label_fractions": {n: float(np.mean(arr == n)) for n in STATE_NAMES[k]},
                        "consensus_threshold": s.consensus_threshold, "consensus_n_regions": len(regs),
                        "settings": asdict(s), "fit_sec": round(fit_sec, 1),
                        "decode_sec": round(time.perf_counter() - t0, 1),
                    }
                    if params is not None:
                        info["global_robust_median"], info["global_robust_scale"] = params
                    with open(d / "fit_info.json", "w") as f:
                        json.dump(info, f, indent=2)
                    log(f"[{gene_id}] {name}: LL={m.log_likelihood:.1f} BIC={bic:.1f} ({fit_sec:.0f}s)")
                rows.append({"gene": gene_id, "scaling": scaling, "emission": emission, "n_states": k,
                             "model": name, "log_likelihood": info["log_likelihood"],
                             "aic": info["aic"], "bic": info["bic"], "n_obs": info["n_obs"]})
    comp = pd.DataFrame(rows)
    # merge with models fitted in earlier runs (e.g. other states/emissions)
    cpath = gene_dir / "model_comparison.csv"
    if cpath.exists():
        old = pd.read_csv(cpath)
        comp = pd.concat([old[~old.model.isin(comp.model)], comp], ignore_index=True)
    comp = comp.sort_values(["scaling", "bic"]).reset_index(drop=True)
    comp["best_bic_within_scaling"] = comp.groupby("scaling").bic.transform("min") == comp.bic
    comp["best_aic_within_scaling"] = comp.groupby("scaling").aic.transform("min") == comp.aic
    comp.to_csv(cpath, index=False)
    return comp


def group_consensus(matrix_path: Path, model_dir: Path, samples: Optional[List[str]], out_bed: Path,
                    threshold: float = 0.7, gap: int = 5, min_len: int = 3, emission: Optional[str] = None):
    """Consensus regions of a sample group (e.g. one cell type) with an already fitted model."""
    model_dir = Path(model_dir)
    m = FeatureSegHMM.load(model_dir / "model.json", emission=emission)
    info = json.load(open(model_dir / "fit_info.json")) if (model_dir / "fit_info.json").exists() else {}
    scaling = info.get("scaling") or ("global_robust" if "global_robust" in model_dir.name else "zscore")
    raw = read_attribution_matrix(matrix_path)
    # global scaling parameters always come from the full matrix used for fitting
    params = robust_global_params(raw) if scaling == "global_robust" else None
    if samples:
        missing = [x for x in samples if x not in raw.index]
        if missing:
            raise ValueError(f"{len(missing)} samples not in the matrix, e.g. {missing[:3]}")
        raw = raw.loc[samples]
    _, mean_post = decode_samples(m, raw, scaling, params, gap, min_len)
    regs = consensus_regions(mean_post, m.n_states, raw.columns, threshold, gap, min_len)
    write_bed(regs, out_bed, track_name=f"{model_dir.name}_group")
    return regs
