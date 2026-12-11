import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold as SkKFold
from sklearn.model_selection import cross_val_score as sk_cross_val_score

from mlfs.core.metrics import log_loss, r2_score
from mlfs.core.splits import KFold, cross_val_score, train_test_split


def test_train_test_split_sizes_and_pairing():
    X = np.arange(40).reshape(20, 2)
    y = np.arange(20)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, seed=1)
    assert len(X_te) == len(y_te) == 6 and len(X_tr) == len(y_tr) == 14
    np.testing.assert_array_equal(X_tr[:, 0] // 2, y_tr)  # rows stay paired
    np.testing.assert_array_equal(X_te[:, 0] // 2, y_te)
    assert sorted(np.concatenate([y_tr, y_te])) == list(range(20))  # a partition


def test_train_test_split_size_rule_matches_sklearn():
    from sklearn.model_selection import train_test_split as sk_split
    for n in (10, 11, 37):
        for frac in (0.1, 0.25, 0.33):
            ours = train_test_split(np.arange(n), test_size=frac)
            ref = sk_split(np.arange(n), test_size=frac, random_state=0)
            assert len(ours[1]) == len(ref[1])


def test_train_test_split_is_reproducible_and_seed_dependent():
    a = train_test_split(np.arange(50), seed=3)
    b = train_test_split(np.arange(50), seed=3)
    c = train_test_split(np.arange(50), seed=4)
    np.testing.assert_array_equal(a[1], b[1])
    assert not np.array_equal(a[1], c[1])


def test_train_test_split_int_size_and_no_shuffle():
    tr, te = train_test_split(np.arange(10), test_size=3, shuffle=False)
    np.testing.assert_array_equal(te, [0, 1, 2])
    np.testing.assert_array_equal(tr, np.arange(3, 10))


@pytest.mark.parametrize("bad", [0, 10, 0.0, 1.0, 1.5])
def test_train_test_split_rejects_empty_sides(bad):
    with pytest.raises(ValueError):
        train_test_split(np.arange(10), test_size=bad)


def test_train_test_split_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        train_test_split(np.arange(10), np.arange(9))


@pytest.mark.parametrize("n,k", [(10, 3), (12, 4), (7, 7), (23, 5)])
def test_kfold_partitions_and_balances(n, k):
    folds = list(KFold(k, shuffle=True, seed=0).split(np.zeros(n)))
    assert len(folds) == k
    tests = np.concatenate([te for _, te in folds])
    assert sorted(tests) == list(range(n))
    sizes = [len(te) for _, te in folds]
    assert max(sizes) - min(sizes) <= 1
    for tr, te in folds:
        assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == n


@pytest.mark.parametrize("n,k", [(10, 3), (23, 5), (6, 2)])
def test_kfold_matches_sklearn_without_shuffle(n, k):
    ours = list(KFold(k).split(np.zeros(n)))
    ref = list(SkKFold(k).split(np.zeros(n)))
    for (tr, te), (rtr, rte) in zip(ours, ref):
        np.testing.assert_array_equal(tr, rtr)
        np.testing.assert_array_equal(te, rte)


def test_kfold_shuffle_is_reproducible():
    a = [te for _, te in KFold(4, shuffle=True, seed=7).split(np.zeros(20))]
    b = [te for _, te in KFold(4, shuffle=True, seed=7).split(np.zeros(20))]
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_kfold_rejects_bad_n_splits():
    with pytest.raises(ValueError):
        KFold(1)
    with pytest.raises(ValueError):
        list(KFold(5).split(np.zeros(3)))


def test_cross_val_score_matches_sklearn(rng):
    X = rng.normal(size=(60, 3))
    y = X @ [1.0, -2.0, 0.5] + 0.5 * rng.normal(size=60)
    ours = cross_val_score(LinearRegression(), X, y, r2_score, n_splits=5,
                           shuffle=False)
    ref = sk_cross_val_score(LinearRegression(), X, y, cv=SkKFold(5), scoring="r2")
    np.testing.assert_allclose(ours, ref, atol=1e-12)


def test_cross_val_score_does_not_fit_the_callers_model(rng):
    model = LinearRegression()
    X, y = rng.normal(size=(30, 2)), rng.normal(size=30)
    cross_val_score(model, X, y, r2_score)
    assert not hasattr(model, "coef_")


def test_cross_val_score_with_predict_proba(rng):
    X = rng.normal(size=(80, 2))
    y = (X[:, 0] + 0.5 * rng.normal(size=80) > 0).astype(int)
    scores = cross_val_score(LogisticRegression(), X, y,
                             lambda yt, P: log_loss(yt, P), n_splits=4,
                             method="predict_proba")
    assert scores.shape == (4,) and np.all((scores > 0) & (scores < np.log(2)))
