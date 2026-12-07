import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from adr_harmonic.fast_metrics import ap_cols, auroc_cols


def test_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    for _ in range(20):
        n, m = rng.integers(5, 60), 30
        Y = (rng.random((n, m)) < rng.uniform(0.05, 0.5)).astype(float)
        Y[0], Y[1] = 1, 0                                    # every column has both classes
        S = np.round(rng.random((n, m)), rng.integers(1, 3))  # coarse rounding creates ties
        ref_roc = [roc_auc_score(Y[:, j], S[:, j]) for j in range(m)]
        ref_ap = [average_precision_score(Y[:, j], S[:, j]) for j in range(m)]
        assert np.allclose(auroc_cols(Y, S), ref_roc)
        assert np.allclose(ap_cols(Y, S), ref_ap)
