"""Per-sample cleanup of decoded state labels (gap filling and minimum length).

Defaults: gaps of at most 5 bins are filled, stretches shorter than 3 bins removed.

2 states  background gaps flanked on both sides by the same active state are
          filled with that state; active runs shorter than min_len -> background.
3 states  two levels:
          1a background gap (<= gap) between active bins          -> low_active
          1b active stretch (low + high together) < min_len         -> background
          2a low_active gap (<= gap) between high_active bins      -> high_active
          2b high_active stretch < min_len                         -> low_active
4 states  background_1 and background_2 are treated as one background class for
          the 3-state rule; background bins keep their decoded level, and active
          bins removed by the minimum-length rule become background_2.
"""
import numpy as np
from scipy.ndimage import label

BG, ACTIVE = "background", "active"
LOW, HIGH = "low_active", "high_active"
BG1, BG2 = "background_1", "background_2"


def _runs(mask: np.ndarray):
    """Start and (exclusive) end of every maximal True run."""
    m = np.concatenate([[0], mask.astype(np.int8), [0]])
    d = np.diff(m)
    return np.where(d == 1)[0], np.where(d == -1)[0]


def clean_2state(labels, gap: int = 5, min_len: int = 3, background: str = BG) -> np.ndarray:
    original = np.asarray(labels, dtype=object).copy()
    result = original.copy()
    n = len(original)
    i = 0
    while i < n:
        if original[i] != background:
            i += 1
            continue
        start = i
        while i < n and original[i] == background:
            i += 1
        end = i
        if (0 < end - start <= gap and start > 0 and end < n
                and original[start - 1] == original[end] and original[start - 1] != background):
            result[start:end] = original[start - 1]
    for lbl in sorted(set(result) - {background}):
        run_ids, n_runs = label(result == lbl)
        for r in range(1, n_runs + 1):
            if np.sum(run_ids == r) < min_len:
                result[run_ids == r] = background
    return result


def clean_3state(labels, gap: int = 5, min_len: int = 3) -> np.ndarray:
    lab = np.asarray(labels, dtype=object).copy()
    n = len(lab)
    for s, e in zip(*_runs(lab == BG)):                       # 1a
        if s > 0 and e < n and (e - s) <= gap:
            lab[s:e] = LOW
    for s, e in zip(*_runs(lab != BG)):                       # 1b
        if (e - s) < min_len:
            lab[s:e] = BG
    for s, e in zip(*_runs(lab != HIGH)):                     # 2a
        if s > 0 and e < n and (e - s) <= gap and np.all(lab[s:e] == LOW):
            lab[s:e] = HIGH
    for s, e in zip(*_runs(lab == HIGH)):                     # 2b
        if (e - s) < min_len:
            lab[s:e] = LOW
    return lab


def clean_4state(labels, gap: int = 5, min_len: int = 3) -> np.ndarray:
    orig = np.asarray(labels, dtype=object)
    is_bg = (orig == BG1) | (orig == BG2)
    cleaned = clean_3state(np.where(is_bg, BG, orig).astype(object), gap, min_len)
    out = cleaned.copy()
    bg_now = cleaned == BG
    out[bg_now & is_bg] = orig[bg_now & is_bg]
    out[bg_now & ~is_bg] = BG2
    return out


def clean(labels, n_states: int, gap: int = 5, min_len: int = 3) -> np.ndarray:
    if n_states == 2:
        return clean_2state(labels, gap, min_len)
    if n_states == 3:
        return clean_3state(labels, gap, min_len)
    if n_states == 4:
        return clean_4state(labels, gap, min_len)
    raise ValueError("n_states must be 2, 3 or 4")
