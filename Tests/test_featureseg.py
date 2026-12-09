import numpy as np
import pandas as pd
import pytest

from featureseg import FeatureSegHMM, clean, n_free_params, scale_matrix
from featureseg.cli import main


def simulate(n_samples=6, n_bins=1500, seed=0):
    """Background with a few strong stretches, signed like IG attributions."""
    rng = np.random.default_rng(seed)
    cols = [f"1-{1000 + 100 * i}-{1100 + 100 * i}" for i in range(n_bins)]
    data = rng.normal(0, 0.2, (n_samples, n_bins))
    for s in range(n_samples):
        for start in (n_bins // 7, n_bins // 2, 4 * n_bins // 5):
            data[s, start:start + 40] += rng.choice([-1, 1]) * rng.normal(3, 0.5, 40)
    return pd.DataFrame(data, index=[f"S{i}" for i in range(n_samples)], columns=cols)


def test_cleanup_rules():
    assert list(clean(["active", "background", "background", "active", "active"], 2, gap=5, min_len=3)) == \
        ["active"] * 5
    assert list(clean(["background", "active", "active", "background"], 2, gap=5, min_len=3)) == \
        ["background"] * 4
    lab3 = ["high_active"] * 3 + ["low_active"] * 2 + ["high_active"] * 3
    assert list(clean(lab3, 3)) == ["high_active"] * 8
    lab4 = ["background_1", "high_active", "background_1"]
    assert list(clean(lab4, 4)) == ["background_1", "background_2", "background_1"]


def test_n_params():
    assert [n_free_params(k) for k in (2, 3, 4)] == [7, 14, 23]


@pytest.mark.parametrize("emission", ["gaussian", "laplace"])
@pytest.mark.parametrize("scaling", ["zscore", "global_robust"])
def test_fit_recovers_active_stretches(emission, scaling):
    raw = simulate()
    X, lengths, params = scale_matrix(raw, scaling)
    m = FeatureSegHMM(n_states=2, emission=emission, n_restarts=1).fit(X, lengths)
    labels, post = m.decode(X[:lengths[0]])
    truth = np.zeros(lengths[0], bool)
    for start in (1500 // 7, 1500 // 2, 4 * 1500 // 5):
        truth[start:start + 40] = True
    assert np.mean((labels == "active") == truth) > 0.95
    assert np.allclose(post.sum(1), 1)


def test_cli_end_to_end(tmp_path):
    raw = simulate(n_samples=4, n_bins=800)
    f = tmp_path / "GENE1_full_explainability_R.csv"
    raw.to_csv(f)
    out = tmp_path / "res"
    assert main(["fit", "--input", str(f), "--out", str(out), "--states", "2", "3",
                 "--emissions", "gaussian", "--scalings", "zscore"]) == 0
    comp = pd.read_csv(out / "GENE1" / "model_comparison.csv")
    assert set(comp.model) == {"gaussian_zscore_2state", "gaussian_zscore_3state"}
    labels = pd.read_csv(out / "GENE1" / "gaussian_zscore_3state" / "per_sample_labels.csv.gz", index_col=0)
    assert labels.shape == (4, 800)
    bed = out / "group.bed"
    assert main(["consensus", "--input", str(f), "--model-dir", str(out / "GENE1" / "gaussian_zscore_3state"),
                 "--out", str(bed)]) == 0
    assert bed.exists()
