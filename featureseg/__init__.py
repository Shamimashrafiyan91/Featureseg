"""FeatureSeg: segmentation of feature-attribution profiles with hidden Markov models."""
from .model import FeatureSegHMM, STATE_NAMES, n_free_params
from .preprocess import scale_matrix, scale_row, robust_global_params
from .cleanup import clean
from .pipeline import Settings, run_gene, group_consensus

__version__ = "0.1.0"
