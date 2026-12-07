"""Evaluation: per-side-effect AUROC/AUPRC, Fmax, Benjamini-Hochberg."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

TIE_DECIMALS = 10
FMAX_THRESHOLDS = np.round(np.arange(0.01, 1.0001, 0.01), 2)


def evaluable(Y_train: np.ndarray, Y_test: np.ndarray) -> np.ndarray:
    """Paper Sec. 2.4: >= 1 positive training drug, >= 1 positive and >= 1 negative test drug."""
    n_test = Y_test.shape[0]
    pos_test = Y_test.sum(axis=0)
    return (Y_train.sum(axis=0) > 0) & (pos_test > 0) & (pos_test < n_test)


def per_label(Y_train: np.ndarray, Y_test: np.ndarray, scores: np.ndarray) -> dict[str, np.ndarray]:
    """AUROC and AUPRC (average precision) of every evaluable side effect in one fold."""
    scores = np.round(scores, TIE_DECIMALS)
    cols = np.nonzero(evaluable(Y_train, Y_test))[0]
    auroc = np.array([roc_auc_score(Y_test[:, j], scores[:, j]) for j in cols])
    auprc = np.array([average_precision_score(Y_test[:, j], scores[:, j]) for j in cols])
    prev = Y_test[:, cols].mean(axis=0)
    return {"col": cols, "auroc": auroc, "auprc": auprc, "prevalence": prev}


def fmax(Y_true: np.ndarray, S: np.ndarray,
         recall_over: str = "annotated") -> tuple[float, float, np.ndarray]:
    """Protein-centric Fmax (Radivojac et al. 2013), here drug-centric.

    precision(t): mean over drugs with >= 1 predicted side effect (and, as in the authors' code and CAFA,
    >= 1 true side effect). recall(t): mean over drugs with >= 1 true side effect when
    recall_over="annotated" (code, CAFA), or over all test drugs when recall_over="all" (paper Eq. 5 text).
    Returns (Fmax, best threshold, F(t) curve).
    """
    S = np.round(S, TIE_DECIMALS)
    n_true = Y_true.sum(axis=1)
    has_true = n_true > 0
    F = np.zeros(len(FMAX_THRESHOLDS))
    for i, t in enumerate(FMAX_THRESHOLDS):
        P = S >= t
        tp = (P & (Y_true == 1)).sum(axis=1)
        n_pred = P.sum(axis=1)
        covered = has_true & (n_pred > 0)
        pr = (tp[covered] / n_pred[covered]).mean() if covered.any() else 0.0
        if recall_over == "annotated":
            rc = (tp[has_true] / n_true[has_true]).mean()
        else:
            rc = np.mean(np.divide(tp, n_true, out=np.zeros(len(tp)), where=n_true > 0))
        F[i] = 2 * pr * rc / (pr + rc) if pr + rc > 0 else 0.0
    best = int(np.argmax(F))
    return float(F[best]), float(FMAX_THRESHOLDS[best]), F


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    adj = p[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adj, 1.0)
    return out
