import numpy as np
import pytest

from mlfs.core.validation import add_intercept, check_X, check_Xy, encode_labels


def test_check_X_copies_and_validates(rng):
    X = rng.normal(size=(5, 2))
    Xc = check_X(X)
    Xc[0, 0] = 99.0
    assert X[0, 0] != 99.0
    assert check_X([[1, 2]]).dtype == float
    assert check_X(np.zeros((3, 0))).shape == (3, 0)   # intercept-only is allowed
    check_X(X, n_features=2)
    bad_nan, bad_inf = X.copy(), X.copy()
    bad_nan[1, 1], bad_inf[2, 0] = np.nan, np.inf
    for bad, match in [(X[:, 0], "2-d"), (X[:0], "no rows"), (bad_nan, "NaN"),
                       (bad_inf, "inf")]:
        with pytest.raises(ValueError, match=match):
            check_X(bad)
    with pytest.raises(ValueError, match=r"\(n, 3\)"):
        check_X(X, n_features=3)


def test_check_Xy_copies_and_validates(rng):
    X, y = rng.normal(size=(5, 2)), rng.normal(size=5)
    Xc, yc = check_Xy(X, y)
    Xc[0, 0] = yc[0] = 99.0
    assert X[0, 0] != 99.0 and y[0] != 99.0
    y_nan = y.copy()
    y_nan[3] = np.nan
    for bad_X, bad_y in [(X[:, 0], y), (X, y[:, None]), (X, y[:-1]),
                         (X[:0], y[:0]), (X, y_nan)]:
        with pytest.raises(ValueError):
            check_Xy(bad_X, bad_y)


def test_add_intercept(rng):
    X = rng.normal(size=(4, 3))
    A = add_intercept(X)
    assert A.shape == (4, 4)
    np.testing.assert_array_equal(A[:, 0], 1.0)
    np.testing.assert_array_equal(A[:, 1:], X)
    B = add_intercept(X, fit_intercept=False)
    np.testing.assert_array_equal(B, X)
    assert B is not X


@pytest.mark.parametrize("y, classes", [
    ([3, 1, 2, 1, 3], [1, 2, 3]),
    (["b", "a", "c", "a"], ["a", "b", "c"]),
    ([True, False, True], [False, True]),
])
def test_encode_labels_round_trips_in_sorted_order(y, classes):
    got, idx = encode_labels(y)
    np.testing.assert_array_equal(got, classes)
    assert idx.dtype.kind == "i" and idx.shape == (len(y),)
    np.testing.assert_array_equal(got[idx], y)


def test_encode_labels_rejects_bad_shapes():
    with pytest.raises(ValueError, match="1-d"):
        encode_labels([[0, 1], [1, 0]])
    with pytest.raises(ValueError, match="empty"):
        encode_labels([])
