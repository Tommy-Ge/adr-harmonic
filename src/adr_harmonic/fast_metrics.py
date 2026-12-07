"""Column-wise AUROC and average precision for a whole score matrix at once.

Same values as sklearn's roc_auc_score / average_precision_score (ties included), but vectorised over
side effects, which makes repeated cross-validation over thousands of side effects cheap.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def auroc_cols(Y: np.ndarray, S: np.ndarray) -> np.ndarray:
    """AUROC of each column (Mann-Whitney form, ties count 1/2). Columns need >= 1 positive and negative."""
    R = rankdata(S, axis=0)                       # average ranks for ties
    P = Y.sum(axis=0)
    N = Y.shape[0] - P
    return ((R * Y).sum(axis=0) - P * (P + 1) / 2) / (P * N)


def ap_cols(Y: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Average precision of each column, with tied scores forming one threshold (as sklearn)."""
    order = np.argsort(-S, axis=0, kind="stable")
    Ss = np.take_along_axis(S, order, axis=0)
    Ys = np.take_along_axis(Y, order, axis=0)
    tp = np.cumsum(Ys, axis=0)
    k = np.arange(1, S.shape[0] + 1)[:, None]
    is_end = np.ones_like(Ss, dtype=bool)         # last position of each group of tied scores
    is_end[:-1] = Ss[:-1] != Ss[1:]
    E = np.where(is_end, tp, 0.0)
    prev = np.vstack([np.zeros((1, S.shape[1])), np.maximum.accumulate(E, axis=0)[:-1]])
    contrib = np.where(is_end, (tp - prev) * tp / k, 0.0)
    return contrib.sum(axis=0) / Y.sum(axis=0)
