import numpy as np
import pytest
from sklearn.naive_bayes import BernoulliNB as SkBernoulliNB
from sklearn.naive_bayes import MultinomialNB as SkMultinomialNB

from mlfs.generative.naive_bayes import BernoulliNB, MultinomialNB, bag_of_words


def _softmax_rows(W):
    E = np.exp(W - W.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


# ------------------------------------------------- 1. stationarity of the MLE


def test_bernoulli_mle_is_stationary(binary_counts, jacobian):
    X, y = binary_counts
    m = BernoulliNB(alpha=0.0).fit(X, y)
    assert np.all((m.feature_prob_ > 0) & (m.feature_prob_ < 1))
    logit = np.log(m.feature_prob_) - np.log1p(-m.feature_prob_)
    priors = m.priors_

    def mean_loglik(t):
        phi = 1.0 / (1.0 + np.exp(-t.reshape(logit.shape)))
        ll = X @ np.log(phi).T + (1 - X) @ np.log1p(-phi).T + np.log(priors)
        return ll[np.arange(len(y)), y].mean()

    assert mean_loglik(logit.ravel()) == pytest.approx(m.log_likelihood(X, y), rel=1e-12)
    assert np.max(np.abs(jacobian(mean_loglik, logit.ravel()))) < 1e-7


def test_multinomial_mle_is_stationary(word_counts, jacobian):
    X, y = word_counts
    m = MultinomialNB(alpha=0.0).fit(X, y)
    assert np.all(m.feature_prob_ > 0)
    W0 = np.log(m.feature_prob_)  # softmax parameters: phi stays on the simplex

    def mean_loglik(w):
        ll = X @ np.log(_softmax_rows(w.reshape(W0.shape))).T + np.log(m.priors_)
        return ll[np.arange(len(y)), y].mean()

    assert mean_loglik(W0.ravel()) == pytest.approx(m.log_likelihood(X, y), rel=1e-12)
    assert np.max(np.abs(jacobian(mean_loglik, W0.ravel()))) < 1e-7


# -------------------------------------------------- 2. agreement with sklearn


def _assert_matches(m, sk, X):
    tol = dict(rtol=0, atol=1e-10)
    np.testing.assert_allclose(m.feature_log_prob_, sk.feature_log_prob_, **tol)
    np.testing.assert_allclose(np.log(m.priors_), sk.class_log_prior_, **tol)
    np.testing.assert_allclose(m.predict_joint_log_proba(X), sk.predict_joint_log_proba(X), **tol)
    np.testing.assert_allclose(m.predict_proba(X), sk.predict_proba(X), **tol)
    np.testing.assert_array_equal(m.predict(X), sk.predict(X))


@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_bernoulli_matches_sklearn(binary_counts, alpha):
    X, y = binary_counts
    _assert_matches(BernoulliNB(alpha=alpha).fit(X, y),
                    SkBernoulliNB(alpha=alpha).fit(X, y), X)


@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_bernoulli_binarize_matches_sklearn(rng, alpha):
    X = rng.random((200, 10))
    y = rng.integers(0, 2, 200)
    _assert_matches(BernoulliNB(alpha=alpha, binarize=0.5).fit(X, y),
                    SkBernoulliNB(alpha=alpha, binarize=0.5).fit(X, y), X)


@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_multinomial_matches_sklearn(word_counts, alpha):
    X, y = word_counts
    _assert_matches(MultinomialNB(alpha=alpha).fit(X, y),
                    SkMultinomialNB(alpha=alpha).fit(X, y), X)


# ----------------------------------------------------------- 3. invariants


def test_laplace_is_one_fake_example_of_each_outcome(binary_counts, word_counts):
    X, y = binary_counts
    K, p = 3, X.shape[1]
    fake_X = np.vstack([X] + [np.ones((1, p)), np.zeros((1, p))] * K)
    fake_y = np.concatenate([y, np.repeat(np.arange(K), 2)])
    np.testing.assert_allclose(BernoulliNB(alpha=1.0).fit(X, y).feature_prob_,
                               BernoulliNB(alpha=0.0).fit(fake_X, fake_y).feature_prob_,
                               rtol=1e-14)
    X, y = word_counts
    V = X.shape[1]
    fake_X = np.vstack([X, np.ones((K, V))])
    fake_y = np.concatenate([y, np.arange(K)])
    np.testing.assert_allclose(MultinomialNB(alpha=1.0).fit(X, y).feature_prob_,
                               MultinomialNB(alpha=0.0).fit(fake_X, fake_y).feature_prob_,
                               rtol=1e-14)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_probabilities_are_valid(binary_counts, word_counts, alpha):
    phi = MultinomialNB(alpha=alpha).fit(*word_counts).feature_prob_
    np.testing.assert_allclose(phi.sum(axis=1), 1.0, rtol=1e-14)  # notes 4.2.1
    phi = BernoulliNB(alpha=alpha).fit(*binary_counts).feature_prob_
    assert np.all((phi >= 0) & (phi <= 1))
    if alpha > 0:
        assert np.all((phi > 0) & (phi < 1))


@pytest.mark.parametrize("model", [BernoulliNB, MultinomialNB])
def test_unseen_word_is_the_notes_zero_over_zero(model, rng):
    """Notes 4.2.1: a word ("neurips") never seen in training."""
    X = (rng.random((40, 6)) < 0.5).astype(float)
    X[:, 5] = 0  # word 5 never occurs
    y = np.repeat([0, 1], 20)
    test = np.ones((1, 6))
    m = model(alpha=0.0).fit(X, y)
    assert np.all(m.predict_joint_log_proba(test) == -np.inf)
    assert np.all(np.isnan(m.predict_proba(test)))
    m = model(alpha=1.0).fit(X, y)
    P = m.predict_proba(test)
    assert np.all(np.isfinite(P)) and P.sum() == pytest.approx(1.0)


def test_alpha_zero_ignores_absent_impossible_words(rng):
    """0 * log 0 = 0: an unseen word that is absent from the test document costs nothing."""
    X = rng.poisson(2.0, size=(40, 6)).astype(float)
    X[:20, 5] = 0  # word 5 never occurs in class 0
    y = np.repeat([0, 1], 20)
    m = MultinomialNB(alpha=0.0).fit(X, y)
    test = np.array([[1.0, 2, 0, 1, 3, 0]])
    assert np.all(np.isfinite(m.predict_joint_log_proba(test)))
    test[0, 5] = 1
    jll = m.predict_joint_log_proba(test)
    assert jll[0, 0] == -np.inf and np.isfinite(jll[0, 1])
    np.testing.assert_allclose(m.predict_proba(test), [[0.0, 1.0]])


def test_bag_of_words_matches_the_notes_double_sum(rng):
    V, K = 12, 2
    docs = [list(rng.integers(0, V, rng.integers(1, 15))) for _ in range(60)]
    y = rng.integers(0, K, 60)
    m = MultinomialNB(alpha=1.0).fit(bag_of_words(docs, V), y)
    # notes 4.2.2: phi_{v|k} = (1 + sum_i sum_j 1{x_j = v and y = k}) / (|V| + sum_i 1{y = k} d_i)
    phi = np.zeros((K, V))
    for k in range(K):
        for v in range(V):
            num = 1 + sum(1 for i, d in enumerate(docs) if y[i] == k for x in d if x == v)
            den = V + sum(len(d) for i, d in enumerate(docs) if y[i] == k)
            phi[k, v] = num / den
    np.testing.assert_allclose(m.feature_prob_, phi, rtol=1e-14)
    # the joint log-likelihood is the sum over the sequence, in any order
    doc = docs[0]
    expected = [sum(np.log(phi[k, x]) for x in doc) + np.log(m.priors_[k]) for k in range(K)]
    np.testing.assert_allclose(m.predict_joint_log_proba(bag_of_words([doc], V))[0], expected,
                               rtol=1e-12)
    shuffled = list(rng.permutation(doc))
    np.testing.assert_array_equal(bag_of_words([shuffled], V), bag_of_words([doc], V))


# ------------------------------------------------------------ 4. behaviour


def test_bad_inputs_raise(rng):
    y = np.array([0, 1, 0, 1])
    with pytest.raises(ValueError, match="non-negative"):
        MultinomialNB().fit(np.array([[1.0, -1], [0, 2], [1, 1], [2, 0]]), y)
    with pytest.raises(ValueError, match="0/1"):
        BernoulliNB(binarize=None).fit(np.array([[1.0, 2], [0, 1], [1, 1], [0, 0]]), y)
    m = BernoulliNB(binarize=None).fit(np.array([[1.0, 0], [0, 1], [1, 1], [0, 0]]), y)
    with pytest.raises(ValueError, match="0/1"):
        m.predict(np.array([[0.5, 0.0]]))
    for model in (BernoulliNB, MultinomialNB):
        with pytest.raises(ValueError, match="alpha"):
            model(alpha=-1.0)
    with pytest.raises(ValueError, match="no words"):
        MultinomialNB(alpha=0.0).fit(np.array([[0.0, 0], [0, 0], [1, 2], [3, 0]]), y=[0, 0, 1, 1])


def test_bag_of_words_edge_cases():
    np.testing.assert_array_equal(bag_of_words([[], [2, 2, 0]], 3), [[0, 0, 0], [1, 0, 2]])
    with pytest.raises(ValueError, match="outside"):
        bag_of_words([[0, 3]], 3)
    with pytest.raises(ValueError, match="outside"):
        bag_of_words([[-1]], 3)
    with pytest.raises(ValueError, match="integer"):
        bag_of_words([[0.5]], 3)
    with pytest.raises(ValueError):
        bag_of_words([[0]], 0)


@pytest.mark.parametrize("model", [BernoulliNB, MultinomialNB])
def test_string_labels_and_inputs_untouched(model, word_counts):
    X, y = word_counts
    labels = np.array(["ham", "spam", "eggs"])[y]
    X0 = X.copy()
    m = model().fit(X, labels)
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(m.classes_, ["eggs", "ham", "spam"])
    assert set(m.predict(X)) <= {"eggs", "ham", "spam"}
    assert m.score(X, labels) > 0.5
