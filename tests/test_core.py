import numpy as np
import pytest

from adr_harmonic import data, metrics, model


def test_jaccard_small():
    A = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 1], [0, 0, 0]])
    S = data.jaccard(A)
    assert S[0, 1] == pytest.approx(0.5)
    assert S[0, 2] == 0 and S[2, 3] == 0          # empty row gives 0, not nan
    assert np.all(np.diag(S) == 0)
    assert np.allclose(S, S.T)


def test_harmonic_path_graph_is_linear_interpolation():
    # path 0-1-2-3-4 with unit weights, ends labelled 0 and 1: harmonic solution is linear
    n = 5
    W = np.zeros((n, n))
    for i in range(n - 1):
        W[i, i + 1] = W[i + 1, i] = 1.0
    Y = np.array([[0.0], [0], [0], [0], [1]])
    f = model.harmonic(W, Y, np.array([0, 4]), np.array([1, 2, 3]), eps=0.0)
    assert np.allclose(f[:, 0], [0.25, 0.5, 0.75])


def test_harmonic_mean_value_property():
    rng = np.random.default_rng(0)
    n = 30
    W = rng.random((n, n))
    W = (W + W.T) / 2
    np.fill_diagonal(W, 0)
    Y = (rng.random((n, 4)) < 0.3).astype(float)
    train, test = np.arange(20), np.arange(20, 30)
    F = model.harmonic(W, Y, train, test, eps=0.0)
    full = Y.copy()
    full[test] = F
    # each unlabelled node equals the weighted mean of its neighbours
    assert np.allclose(F, (W[test] @ full) / W[test].sum(axis=1, keepdims=True))
    assert F.min() >= 0 and F.max() <= 1


def test_knn_fraction():
    W = np.array([[0, .9, .1, .5], [.9, 0, .2, .3], [.1, .2, 0, .8], [.5, .3, .8, 0]])
    Y = np.array([[1.0], [0], [1], [0]])
    s = model.knn(W, Y, train=np.array([0, 1, 2]), test=np.array([3]), k=2)
    assert s[0, 0] == pytest.approx(1.0)          # nearest training drugs: 2 (0.8) and 0 (0.5)


def test_fmax_perfect():
    Y = np.array([[1, 0, 1], [0, 1, 0]], dtype=float)
    f, t, _ = metrics.fmax(Y, Y * 0.9)
    assert f == pytest.approx(1.0)


def test_benjamini_hochberg():
    p = np.array([0.01, 0.04, 0.03, 0.2])
    assert np.allclose(metrics.benjamini_hochberg(p), [0.04, 0.0533333, 0.0533333, 0.2])


@pytest.mark.skipif(not data.SE_FILE.exists(), reason="run scripts/fetch_data.sh first")
def test_dataset_sizes_match_paper():
    ds = data.build(0.3)
    assert ds.n_shared == 777
    assert len(ds.drugs) == 536
    assert ds.Y.shape == (536, 5599)
    assert int((np.triu(ds.W, 1) > 0).sum()) == 36726


def _random_graph(n=40, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.random((n, n)) * (rng.random((n, n)) < 0.3)
    W = np.maximum(W, W.T)
    np.fill_diagonal(W, 0)
    return W


def test_harmonic_operator_reproduces_harmonic():
    W = _random_graph()
    Y = (np.random.default_rng(1).random((40, 5)) < 0.3).astype(float)
    tr, te = np.arange(30), np.arange(30, 40)
    P = model.harmonic_operator(W, tr, te)
    assert np.allclose(P @ Y[tr], model.harmonic(W, Y, tr, te))
    assert np.allclose(P.sum(axis=1), 1, atol=1e-3)       # rows are (almost) probability vectors


def test_standardised_has_unit_variance_under_permutation():
    # Permute one fixed training label vector many times: each test drug's z-score has mean 0 and variance 1
    W = _random_graph(seed=2)
    tr, te = np.arange(30), np.arange(30, 40)
    rng = np.random.default_rng(3)
    y = np.zeros(30)
    y[:7] = 1
    Y = np.zeros((40, 20000))
    for j in range(Y.shape[1]):
        Y[tr, j] = rng.permutation(y)
    Z = model.harmonic_standardised(W, Y, tr, te)
    assert np.allclose(Z.mean(axis=1), 0, atol=0.03)
    assert np.allclose(Z.var(axis=1), 1, atol=0.05)


def test_knn_graph_symmetric_and_sparse():
    W = _random_graph(seed=4)
    G = model.knn_graph(W, 3)
    assert np.allclose(G, G.T)
    assert ((G > 0).sum(axis=1) >= np.minimum(3, (W > 0).sum(axis=1))).all()
    assert np.all((G == 0) | (G == W))
