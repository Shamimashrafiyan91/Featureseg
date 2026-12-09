"""FeatureSegHMM: one HMM per gene, fitted jointly on all samples, decoded per sample.

States are ordered by their fitted centre (mean / location) and named
    K=2: background, active
    K=3: background, low_active, high_active
    K=4: background_1, background_2, low_active, high_active

Fitting (identical to the analyses in the paper)
  * k-means (K clusters, n_init=10) on all values gives the initial centres and
    widths (Gaussian: cluster mean and variance, floored at 1e-6; Laplace:
    cluster median and (c + sum|x - median|) / n, floored at ``min_scale``)
  * sticky initial start / transition probabilities (STARTPROB, TRANSMAT)
  * Baum-Welch, at most 1000 iterations; all parameters are re-estimated
  * Gaussian: hmmlearn GaussianHMM (diag), default tol 1e-2 and covars_prior 0.01,
    one fit (seed = random_state)
  * Laplace: LaplaceHMM, tol 1e-3, additive scale prior 0.01, no hard floor,
    three fits (seeds random_state, random_state+1, random_state+2); the fit with
    the highest log-likelihood is kept
"""
import json
from pathlib import Path
from typing import Optional

import numpy as np
from hmmlearn import hmm
from sklearn.cluster import KMeans

from .laplace_hmm import LaplaceHMM

EMISSIONS = ("gaussian", "laplace")

STATE_NAMES = {
    2: ["background", "active"],
    3: ["background", "low_active", "high_active"],
    4: ["background_1", "background_2", "low_active", "high_active"],
}
TOP_STATE = {2: "active", 3: "high_active", 4: "high_active"}

STARTPROB = {
    2: [0.90, 0.10],
    3: [0.90, 0.05, 0.05],
    4: [0.60, 0.30, 0.05, 0.05],
}
TRANSMAT = {
    2: [[0.95, 0.05],
        [0.10, 0.90]],
    3: [[0.95, 0.04, 0.01],
        [0.03, 0.90, 0.07],
        [0.02, 0.08, 0.90]],
    4: [[0.95, 0.04, 0.008, 0.002],
        [0.04, 0.92, 0.035, 0.005],
        [0.01, 0.03, 0.90, 0.06],
        [0.005, 0.015, 0.08, 0.90]],
}


def n_free_params(k: int) -> int:
    """Centre and width per state + transition + initial probabilities (7, 14, 23 for K=2,3,4)."""
    return 2 * k + k * (k - 1) + (k - 1)


class FeatureSegHMM:
    """
    Parameters
    ----------
    n_states : 2, 3 or 4
    emission : 'gaussian' or 'laplace'
    random_state : base seed (k-means and EM)
    n_restarts : number of fits, the best log-likelihood is kept (default: Laplace 3, Gaussian 1)
    scale_prior : additive prior c on the Laplace scale (Gaussian always uses
        hmmlearn's covars_prior = 0.01)
    min_scale : hard floor on the Laplace scale (0 = none)
    n_iter : maximum EM iterations
    """

    def __init__(self, n_states: int = 4, emission: str = "gaussian", random_state: int = 42,
                 n_restarts: Optional[int] = None, scale_prior: float = 0.01, min_scale: float = 0.0,
                 n_iter: int = 1000):
        if n_states not in STATE_NAMES:
            raise ValueError("n_states must be 2, 3 or 4")
        if emission not in EMISSIONS:
            raise ValueError(f"emission must be one of {EMISSIONS}")
        self.n_states = n_states
        self.emission = emission
        self.random_state = random_state
        self.n_restarts = n_restarts if n_restarts is not None else (3 if emission == "laplace" else 1)
        self.scale_prior = scale_prior
        self.min_scale = min_scale
        self.n_iter = n_iter
        self.model = None
        self.log_likelihood = None
        self.restart_log_likelihoods = []
        self.n_iter_run = None
        self.converged = None

    # ------------------------------------------------------------------ fit
    def _new_model(self, X: np.ndarray, seed: int):
        k = self.n_states
        km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(X)
        order = np.argsort(km.cluster_centers_.flatten())
        if self.emission == "gaussian":
            m = hmm.GaussianHMM(n_components=k, covariance_type="diag", n_iter=self.n_iter,
                                random_state=seed, init_params="")
            m.means_ = km.cluster_centers_[order]
            m.covars_ = np.array([max(np.var(X[km.labels_ == i]), 1e-6) for i in order]).reshape(k, 1)
        else:
            m = LaplaceHMM(n_components=k, min_scale=self.min_scale, scale_prior=self.scale_prior,
                           n_iter=self.n_iter, tol=1e-3, random_state=seed, init_params="")
            m.locs_ = km.cluster_centers_[order]
            scales = []
            for i in order:
                vals = X[km.labels_ == i]
                mad = (self.scale_prior + np.sum(np.abs(vals - np.median(vals)))) / len(vals)
                scales.append(max(mad, self.min_scale))
            m.scales_ = np.array(scales).reshape(k, 1)
            m.n_features = 1
        m.startprob_ = np.array(STARTPROB[k], dtype=float)
        m.transmat_ = np.array(TRANSMAT[k], dtype=float)
        return m

    def fit(self, X: np.ndarray, lengths=None) -> "FeatureSegHMM":
        """X: (n_samples * n_bins, 1) scaled values; lengths: bins per sample."""
        best, best_ll, lls = None, -np.inf, []
        for i in range(self.n_restarts):
            m = self._new_model(X, self.random_state + i)
            m.fit(X, lengths=lengths)
            ll = float(m.score(X, lengths=lengths))
            lls.append(ll)
            if ll > best_ll:
                best, best_ll = m, ll
        self.model, self.log_likelihood, self.restart_log_likelihoods = best, best_ll, lls
        self.n_iter_run = int(best.monitor_.iter)
        self.converged = bool(best.monitor_.converged)
        return self

    # ------------------------------------------------------------ decoding
    @property
    def centres(self) -> np.ndarray:
        return (self.model.means_ if self.emission == "gaussian" else self.model.locs_).flatten()

    @property
    def widths(self) -> np.ndarray:
        """Gaussian: variance; Laplace: scale."""
        if self.emission == "gaussian":
            return np.array([np.ravel(c)[0] for c in self.model.covars_])
        return np.asarray(self.model.scales_).flatten()

    def decode(self, x: np.ndarray):
        """Viterbi labels and posteriors for one sample.

        Returns (labels, posteriors) with posteriors as (n_bins, K) in state-name order.
        """
        order = np.argsort(self.centres)
        rank = {raw: r for r, raw in enumerate(order)}
        names = np.array(STATE_NAMES[self.n_states], dtype=object)
        states = self.model.predict(x)
        post = self.model.predict_proba(x)[:, order]
        return names[[rank[s] for s in states]], post

    def posteriors(self, x: np.ndarray) -> np.ndarray:
        """Posterior state probabilities (n_bins, K), states in name order."""
        return self.model.predict_proba(x)[:, np.argsort(self.centres)]

    def score(self, X: np.ndarray, lengths=None) -> float:
        return float(self.model.score(X, lengths=lengths))

    def aic_bic(self, X: np.ndarray, lengths=None, ll: Optional[float] = None):
        ll = self.score(X, lengths) if ll is None else ll
        p, n = n_free_params(self.n_states), X.shape[0]
        return 2 * p - 2 * ll, p * np.log(n) - 2 * ll

    # --------------------------------------------------------- persistence
    def to_dict(self) -> dict:
        order = np.argsort(self.centres)
        return {
            "featureseg_model": 1, "emission": self.emission, "n_states": self.n_states,
            "state_names": STATE_NAMES[self.n_states],
            "centres": self.centres[order].tolist(), "widths": self.widths[order].tolist(),
            "width_type": "variance" if self.emission == "gaussian" else "scale",
            "startprob": np.asarray(self.model.startprob_)[order].tolist(),
            "transmat": np.asarray(self.model.transmat_)[np.ix_(order, order)].tolist(),
            "log_likelihood": self.log_likelihood, "restart_log_likelihoods": self.restart_log_likelihoods,
            "n_iter_run": self.n_iter_run, "converged": self.converged,
            "random_state": self.random_state, "n_restarts": self.n_restarts,
            "scale_prior": self.scale_prior if self.emission == "laplace" else 0.01,
            "min_scale": self.min_scale if self.emission == "laplace" else None,
        }

    def save(self, path: Path) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path, emission: Optional[str] = None) -> "FeatureSegHMM":
        """Load a model saved by FeatureSeg (or by the original analysis scripts,
        which store means/covars or locs/scales; pass ``emission`` for those)."""
        with open(path) as f:
            p = json.load(f)
        k = int(p["n_states"])
        if "centres" in p:
            emission, centres, widths = p["emission"], np.array(p["centres"]), np.array(p["widths"])
        elif "locs" in p:
            emission, centres, widths = "laplace", np.ravel(p["locs"]), np.ravel(p["scales"])
        else:
            emission = "gaussian"
            centres = np.ravel(p["means"])
            widths = np.array(p["covars"], dtype=float).reshape(k, -1)[:, 0]   # (k,1,1) or (k,1)
        obj = cls(n_states=k, emission=emission, random_state=p.get("random_state", 42),
                  n_restarts=p.get("n_restarts"), scale_prior=p.get("scale_prior", 0.0) or 0.0,
                  min_scale=p.get("min_scale", 0.0) or 0.0)
        if emission == "gaussian":
            m = hmm.GaussianHMM(n_components=k, covariance_type="diag")
            m.means_ = centres.reshape(k, 1)
            m.covars_ = widths.reshape(k, 1)
        else:
            m = LaplaceHMM(n_components=k, min_scale=obj.min_scale, scale_prior=obj.scale_prior)
            m.locs_ = centres.reshape(k, 1)
            m.scales_ = widths.reshape(k, 1)
        m.n_features = 1
        m.startprob_ = np.array(p["startprob"], dtype=float)
        m.transmat_ = np.array(p["transmat"], dtype=float)
        obj.model, obj.log_likelihood = m, p.get("log_likelihood")
        return obj
