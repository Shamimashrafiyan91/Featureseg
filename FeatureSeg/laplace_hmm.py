"""Hidden Markov model with Laplace emissions, built on ``hmmlearn.base.BaseHMM``.

hmmlearn has no Laplace emission, so this class supplies the emission-specific
pieces (log-likelihood, initialisation, M-step) in the same way hmmlearn
implements its own non-Gaussian models.

M-step (per state k, feature f, posterior weights w_t):
    location  lambda_k = weighted median of x_t
    scale     beta_k   = max((c + sum_t w_t |x_t - lambda_k|) / sum_t w_t, min_scale)
with an additive prior ``c = scale_prior`` (the Laplace counterpart of
hmmlearn's ``covars_prior`` for Gaussian emissions) and an optional hard floor
``min_scale``.

The weighted median has no running-sum form, so the (observation, posterior)
pairs of all sequences are kept during the E-step and the update is computed
once on the concatenated data.
"""
import numpy as np
from hmmlearn.base import BaseHMM
from scipy.stats import laplace
from sklearn.cluster import KMeans
from sklearn.utils import check_random_state


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted median of a 1-D array (the Laplace location MLE)."""
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cum_w = np.cumsum(w)
    total = cum_w[-1]
    if total <= 0:
        return float(np.median(values))
    idx = min(int(np.searchsorted(cum_w, total / 2.0)), len(v) - 1)
    return float(v[idx])


class LaplaceHMM(BaseHMM):
    """HMM with one independent Laplace distribution per state and feature.

    Attributes
    ----------
    locs_ : array, shape (n_components, n_features)
    scales_ : array, shape (n_components, n_features)

    Parameters ``params`` / ``init_params`` use 's' (startprob), 't' (transmat),
    'm' (locs_) and 'b' (scales_). All other parameters are as in
    ``hmmlearn.hmm.GaussianHMM``.
    """

    def __init__(self, n_components=1, min_scale=0.0, scale_prior=0.01,
                 startprob_prior=1.0, transmat_prior=1.0, algorithm="viterbi",
                 random_state=None, n_iter=10, tol=1e-2, verbose=False,
                 params="stmb", init_params="stmb", implementation="log"):
        BaseHMM.__init__(self, n_components, startprob_prior=startprob_prior,
                         transmat_prior=transmat_prior, algorithm=algorithm,
                         random_state=random_state, n_iter=n_iter, tol=tol,
                         verbose=verbose, params=params, init_params=init_params,
                         implementation=implementation)
        self.min_scale = min_scale
        self.scale_prior = scale_prior

    # -- initialisation / validation ---------------------------------------
    def _init(self, X, lengths=None):
        super()._init(X, lengths)
        self.random_state = check_random_state(self.random_state)
        needs_locs = self._needs_init("m", "locs_")
        needs_scales = self._needs_init("b", "scales_")
        if needs_locs or needs_scales:
            km = KMeans(n_clusters=self.n_components, n_init=10,
                        random_state=self.random_state).fit(X)
            order = np.argsort(km.cluster_centers_.flatten())
            if needs_locs:
                self.locs_ = km.cluster_centers_[order]
            if needs_scales:
                scales = []
                for i in order:
                    vals = X[km.labels_ == i]
                    med = np.median(vals, axis=0)
                    mad = (self.scale_prior + np.sum(np.abs(vals - med), axis=0)) / len(vals)
                    scales.append(np.maximum(mad, self.min_scale))
                self.scales_ = np.array(scales).reshape(self.n_components, self.n_features)

    def _check(self):
        super()._check()
        self.locs_ = np.atleast_2d(self.locs_)
        n_features = getattr(self, "n_features", self.locs_.shape[1])
        if self.locs_.shape != (self.n_components, n_features):
            raise ValueError("locs_ must have shape (n_components, n_features)")
        self.n_features = n_features
        self.scales_ = np.atleast_2d(self.scales_)
        if self.scales_.shape != (self.n_components, n_features):
            raise ValueError("scales_ must have shape (n_components, n_features)")
        if np.any(self.scales_ <= 0):
            raise ValueError("scales_ must be strictly positive")

    def _get_n_fit_scalars_per_param(self):
        nc, nf = self.n_components, self.n_features
        return {"s": nc - 1, "t": nc * (nc - 1), "m": nc * nf, "b": nc * nf}

    # -- likelihood / sampling ---------------------------------------------
    def _compute_log_likelihood(self, X):
        out = np.empty((len(X), self.n_components))
        for c in range(self.n_components):
            out[:, c] = laplace.logpdf(X, self.locs_[c], self.scales_[c]).sum(axis=1)
        return out

    def _generate_sample_from_state(self, state, random_state):
        return random_state.laplace(self.locs_[state], self.scales_[state])

    # -- M-step ---------------------------------------------------------------
    def _initialize_sufficient_statistics(self):
        stats = super()._initialize_sufficient_statistics()
        stats["obs_chunks"], stats["posteriors_chunks"] = [], []
        return stats

    def _accumulate_sufficient_statistics(self, stats, obs, lattice, posteriors,
                                          fwdlattice, bwdlattice):
        super()._accumulate_sufficient_statistics(stats, obs, lattice, posteriors,
                                                  fwdlattice, bwdlattice)
        if "m" in self.params or "b" in self.params:
            stats["obs_chunks"].append(obs)
            stats["posteriors_chunks"].append(posteriors)

    def _do_mstep(self, stats):
        super()._do_mstep(stats)
        if not ("m" in self.params or "b" in self.params):
            return
        obs = np.concatenate(stats["obs_chunks"], axis=0)
        post = np.concatenate(stats["posteriors_chunks"], axis=0)
        for c in range(self.n_components):
            w = post[:, c]
            if w.sum() < 1e-12:
                continue  # state received no responsibility; keep its parameters
            for f in range(self.n_features):
                if "m" in self.params:
                    self.locs_[c, f] = weighted_median(obs[:, f], w)
                if "b" in self.params:
                    mad = (self.scale_prior + np.sum(w * np.abs(obs[:, f] - self.locs_[c, f]))) / w.sum()
                    self.scales_[c, f] = max(mad, self.min_scale)
