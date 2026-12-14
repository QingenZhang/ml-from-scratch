import numpy as np
import pytest
from sklearn.decomposition import PCA as SkPCA
from sklearn.preprocessing import StandardScaler

from mlfs.decomp.base import covariance
from mlfs.decomp.pca import PCA


@pytest.fixture
def pca_data(rng):
    """n = 300, p = 6, covariance eigenvalues from 10 down to 0.01, random rotation and mean."""
    Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    lam = np.logspace(1, -2, 6)
    return (rng.normal(size=(300, 6)) * np.sqrt(lam)) @ Q.T + rng.normal(size=6) * 5


@pytest.fixture
def scales_data(pca_data):
    return pca_data * np.array([1e3, 1.0, 1e-2, 5.0, 1.0, 0.1])


def _sk(X, **kw):
    return SkPCA(svd_solver="full", **kw).fit(X)


# ------------------------------------------------- agreement with scikit-learn


@pytest.mark.parametrize("k", [None, 1, 3, 6])
def test_matches_sklearn(pca_data, k):
    X = pca_data
    n = X.shape[0]
    ours, sk = PCA(k).fit(X), _sk(X, n_components=k)
    np.testing.assert_allclose(ours.components_, sk.components_, atol=1e-8)
    np.testing.assert_allclose(ours.explained_variance_ratio_, sk.explained_variance_ratio_,
                               rtol=1e-8)
    np.testing.assert_allclose(ours.explained_variance_, sk.explained_variance_ * (n - 1) / n,
                               rtol=1e-8)
    np.testing.assert_allclose(ours.singular_values_, sk.singular_values_, rtol=1e-8)
    np.testing.assert_allclose(ours.transform(X), sk.transform(X), atol=1e-8)
    Y = ours.transform(X[:20])
    np.testing.assert_allclose(ours.inverse_transform(Y), sk.inverse_transform(Y), atol=1e-8)


def test_matches_sklearn_wide(wide_data):
    X = wide_data[0]
    ours, sk = PCA(5).fit(X), _sk(X, n_components=5)
    np.testing.assert_allclose(ours.components_, sk.components_, atol=1e-8)
    np.testing.assert_allclose(ours.transform(X), sk.transform(X), atol=1e-8)
    assert PCA().fit(X).n_components_ == 20


@pytest.mark.parametrize("frac", [0.5, 0.9, 0.99, 0.9999])
def test_float_n_components_matches_sklearn(pca_data, frac):
    assert PCA(frac).fit(pca_data).n_components_ == _sk(pca_data, n_components=frac).n_components_


def test_scaled_matches_standard_scaler(scales_data):
    X = scales_data
    ours = PCA(3, scale=True).fit(X)
    Z = StandardScaler().fit_transform(X)
    sk = _sk(Z, n_components=3)
    np.testing.assert_allclose(ours.components_, sk.components_, atol=1e-8)
    np.testing.assert_allclose(ours.transform(X), sk.transform(Z), atol=1e-8)


def test_whiten_is_sklearn_times_factor(pca_data):
    X = pca_data
    n = X.shape[0]
    ours = PCA(4, whiten=True).fit(X)
    sk = _sk(X, n_components=4, whiten=True)
    np.testing.assert_allclose(ours.transform(X), sk.transform(X) * np.sqrt(n / (n - 1)),
                               atol=1e-8)
    np.testing.assert_allclose(covariance(ours.transform(X)), np.eye(4), atol=1e-10)
    Y = ours.transform(X)
    np.testing.assert_allclose(ours.inverse_transform(Y), PCA(4).fit(X).inverse_transform(
        PCA(4).fit(X).transform(X)), atol=1e-8)


# ------------------------------------------------------- the notes' derivation


def test_components_are_eigenvectors(pca_data):
    m = PCA().fit(pca_data)
    U, lam = m.components_, m.explained_variance_
    S = covariance(pca_data - pca_data.mean(axis=0))
    np.testing.assert_allclose(U @ U.T, np.eye(6), atol=1e-12)
    np.testing.assert_allclose(S @ U.T, U.T * lam, atol=1e-10)
    assert np.all(np.diff(lam) <= 0)


def test_u1_maximises_projected_variance(pca_data, rng):
    Xc = pca_data - pca_data.mean(axis=0)
    m = PCA(1).fit(pca_data)
    u1 = m.components_[0]
    var_u1 = np.mean((Xc @ u1) ** 2)
    np.testing.assert_allclose(var_u1, m.explained_variance_[0], rtol=1e-10)
    R = rng.normal(size=(1000, 6))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    assert np.all(np.mean((Xc @ R.T) ** 2, axis=0) <= var_u1 * (1 + 1e-12))


def test_top_k_basis_maximises_retained_variance(pca_data, rng):
    Xc = pca_data - pca_data.mean(axis=0)
    k = 3
    kept = np.sum(PCA(k).fit_transform(pca_data) ** 2)
    for _ in range(200):
        Q, _ = np.linalg.qr(rng.normal(size=(6, k)))
        assert np.sum((Xc @ Q) ** 2) <= kept * (1 + 1e-12)


@pytest.mark.parametrize("k", [1, 2, 4])
def test_reconstruction_error_is_discarded_variance(pca_data, k):
    lam = PCA().fit(pca_data).explained_variance_
    err = PCA(k).fit(pca_data).reconstruction_error(pca_data)
    np.testing.assert_allclose(err, lam[k:].sum(), rtol=1e-8)


def test_all_components_reconstruct_exactly(pca_data):
    m = PCA().fit(pca_data)
    np.testing.assert_allclose(m.inverse_transform(m.transform(pca_data)), pca_data, atol=1e-10)
    assert m.reconstruction_error(pca_data) < 1e-18 * np.sum(pca_data ** 2)


# ------------------------------------------------------------ solvers agree


@pytest.mark.parametrize("kw", [{}, {"scale": True}, {"whiten": True}])
def test_svd_and_eig_agree(pca_data, kw):
    a = PCA(4, solver="svd", **kw).fit(pca_data)
    b = PCA(4, solver="eig", **kw).fit(pca_data)
    np.testing.assert_allclose(a.components_, b.components_, atol=1e-8)
    np.testing.assert_allclose(a.explained_variance_, b.explained_variance_, rtol=1e-8)
    np.testing.assert_allclose(a.transform(pca_data), b.transform(pca_data), atol=1e-8)


# --------------------------------------------------------------- behaviour


def test_scaled_pca_invariant_to_feature_units(pca_data):
    X2 = pca_data * np.array([1e3, 1, 1, 1e-3, 1, 1])
    a, b = PCA(3, scale=True).fit(pca_data), PCA(3, scale=True).fit(X2)
    np.testing.assert_allclose(a.transform(pca_data), b.transform(X2), atol=1e-8)


def test_constant_feature_no_nan(pca_data):
    X = pca_data.copy()
    X[:, 1] = 7.0
    for solver in ("svd", "eig"):
        m = PCA(scale=True, solver=solver).fit(X)
        assert np.all(np.isfinite(m.transform(X)))
        assert m.explained_variance_[-1] < 1e-12


def test_shapes(pca_data):
    m = PCA(2).fit(pca_data)
    assert m.transform(pca_data[:7]).shape == (7, 2)
    assert m.inverse_transform(np.zeros((7, 2))).shape == (7, 6)
    assert m.components_.shape == (2, 6) and m.n_components_ == 2
    assert m.n_features_in_ == 6 and m.n_samples_ == 300
    np.testing.assert_allclose(m.total_variance_, np.trace(covariance(pca_data - m.mean_)))


@pytest.mark.parametrize("kw", [{"n_components": 0}, {"n_components": 1.5},
                                {"n_components": 0.0}, {"n_components": "mle"},
                                {"n_components": True}, {"solver": "arpack"}])
def test_invalid_arguments_raise(kw):
    with pytest.raises(ValueError):
        PCA(**kw)


def test_errors(pca_data):
    with pytest.raises(ValueError):
        PCA(7).fit(pca_data)
    with pytest.raises(RuntimeError):
        PCA().transform(pca_data)
    m = PCA(2).fit(pca_data)
    with pytest.raises(ValueError):
        m.transform(pca_data[:, :5])
    with pytest.raises(ValueError):
        m.inverse_transform(np.zeros((3, 3)))
    X = pca_data.copy()
    X[:, 1] = 7.0
    with pytest.raises(ValueError):
        PCA(whiten=True).fit(X)


def test_input_not_modified(pca_data):
    X0 = pca_data.copy()
    PCA(3, scale=True, whiten=True).fit_transform(pca_data)
    np.testing.assert_array_equal(pca_data, X0)
