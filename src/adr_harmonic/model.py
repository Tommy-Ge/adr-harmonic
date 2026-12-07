"""Harmonic-function label propagation (Zhu, Ghahramani & Lafferty 2003) and the k-NN baseline.

Paper Sec. 2.3: L = D - W,  f_u = (L_uu + eps I)^{-1} (-L_ul f_l).
"""

from __future__ import annotations

import numpy as np

EPS = 1e-6


def laplacian(W: np.ndarray) -> np.ndarray:
    W = np.array(W, dtype=float)
    np.fill_diagonal(W, 0.0)
    return np.diag(W.sum(axis=1)) - W


def harmonic(W: np.ndarray, Y: np.ndarray, train: np.ndarray, test: np.ndarray,
             eps: float = EPS) -> np.ndarray:
    """Harmonic scores of the test drugs for every column of Y (n_test x n_labels).

    All side effects share one train/test split, so one solve with many right-hand sides suffices.
    """
    L = laplacian(W)
    A = L[np.ix_(test, test)] + eps * np.eye(len(test))
    B = -L[np.ix_(test, train)]
    return np.linalg.solve(A, B @ Y[train])


def knn(W: np.ndarray, Y: np.ndarray, train: np.ndarray, test: np.ndarray, k: int) -> np.ndarray:
    """Share of the k most similar training drugs that carry each side effect (n_test x n_labels).

    Ties in similarity are broken by drug order (stable sort), as in the authors' code.
    """
    sims = W[np.ix_(test, train)]
    nn = np.argsort(-sims, axis=1, kind="stable")[:, :k]
    return Y[train][nn].mean(axis=1)


# ---------------------------------------------------------------------------------------------
# Extensions: variants that change how a drug's connectivity enters its score
# ---------------------------------------------------------------------------------------------

def harmonic_operator(W: np.ndarray, train: np.ndarray, test: np.ndarray, eps: float = EPS) -> np.ndarray:
    """P with f_u = P f_l, i.e. P = (L_uu + eps I)^{-1} W_ul. Rows are (almost) probability vectors:
    a test drug's harmonic score is a weighted average of the training labels."""
    L = laplacian(W)
    A = L[np.ix_(test, test)] + eps * np.eye(len(test))
    return np.linalg.solve(A, -L[np.ix_(test, train)])


def effective_neighbours(P: np.ndarray) -> np.ndarray:
    """1 / sum_k p_k^2 of each (normalised) row: how many training drugs a test drug's score averages."""
    """Returns 0 for a drug with no path to any training drug (all weights ~0)."""
    r = P.sum(axis=1)
    q = (P**2).sum(axis=1)
    return np.divide(r**2, q, out=np.zeros_like(r), where=r > 1e-3)


def harmonic_standardised(W: np.ndarray, Y: np.ndarray, train: np.ndarray, test: np.ndarray,
                          eps: float = EPS) -> np.ndarray:
    """Harmonic score as a z-score under the label-permutation null.

    If the training labels of a side effect were randomly permuted among the n_l training drugs, the
    score f_i = sum_k P_ik y_k would have mean r_i p and variance
        p (1 - p) n_l / (n_l - 1) * (q_i - r_i^2 / n_l),
    with p the training prevalence, r_i = sum_k P_ik and q_i = sum_k P_ik^2 (exact for sampling without
    replacement). A drug that averages over few training drugs (small effective neighbourhood) has a much
    wider null spread than a hub, so raw scores are not comparable across drugs; the z-score removes this.
    """
    P = harmonic_operator(W, train, test, eps)
    Yl = Y[train]
    n_l = len(train)
    f = P @ Yl
    p = Yl.mean(axis=0)
    r = P.sum(axis=1, keepdims=True)
    q = (P**2).sum(axis=1, keepdims=True)
    sd = np.sqrt(np.clip(q - r**2 / n_l, 0, None) * p * (1 - p) * n_l / (n_l - 1))
    return np.divide(f - r * p, sd, out=np.zeros_like(f), where=sd > 0)


def knn_graph(W: np.ndarray, k: int) -> np.ndarray:
    """Keep each drug's k largest similarities, symmetrised (an edge survives if either end keeps it)."""
    W = np.array(W, dtype=float)
    np.fill_diagonal(W, 0.0)
    idx = np.argsort(-W, axis=1, kind="stable")[:, :k]
    M = np.zeros_like(W, dtype=bool)
    np.put_along_axis(M, idx, True, axis=1)
    M &= W > 0
    M |= M.T
    return np.where(M, W, 0.0)


def lgc(W: np.ndarray, Y: np.ndarray, train: np.ndarray, test: np.ndarray, alpha: float = 0.9) -> np.ndarray:
    """Local and global consistency (Zhou et al. 2004): F = (I - alpha D^-1/2 W D^-1/2)^-1 Y0.

    The symmetric normalisation divides every edge by the square root of both end degrees, so hubs do not
    dominate. Test rows of Y0 are zero. Scores are not on the [0, 1] label scale.
    """
    W = np.array(W, dtype=float)
    np.fill_diagonal(W, 0.0)
    d = W.sum(axis=1)
    s = np.divide(1.0, np.sqrt(d), out=np.zeros_like(d), where=d > 0)
    S = s[:, None] * W * s[None, :]
    Y0 = np.zeros_like(Y, dtype=float)
    Y0[train] = Y[train]
    F = np.linalg.solve(np.eye(len(W)) - alpha * S, Y0)
    return F[test]
