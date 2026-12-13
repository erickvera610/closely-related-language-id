"""Classifiers for the closely-related-language identification study (Paper C).

Ten classifiers that cross the order of the character evidence with the learning
paradigm; for each n-gram order there is a generative and a discriminative model.

    evidence             generative                       discriminative
    unigram counts       multinomial naive Bayes (NB)     logistic regression and MLP on standardised
    (order-free)                                          counts (LR-uni, MLP-uni); logistic regression
                                                          on TF-IDF unigrams (LR-uni-tfidf = LR-1)
    bigrams              first-order Markov chain (MC1)   logistic regression on TF-IDF 1-2-grams (LR-12)
    trigrams             second-order chain (MC2)         logistic regression on TF-IDF 1-3-grams
                                                          (LR-ngram = LR-123)
    latent order         hidden Markov model per
                         language (HMM)

plus a nearest-centroid baseline (NC) on unigram relative frequencies. Every
tunable model has five hyperparameter configurations; the HMM has six (see GRIDS).
"""
from __future__ import annotations

import numpy as np
from hmmlearn.hmm import CategoricalHMM
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

UNK = "\u0000"


def char_ngrams(lo, hi):
    """Analyzer for TfidfVectorizer: every character n-gram of a window with lo <= n <= hi.

    These are the n-grams of scikit-learn's analyzer="char", except that runs of spaces are
    not merged. Such runs occur only in shuffled windows; without the merging, the unigram
    counts of a shuffled window are exactly those of the original window (revision, round 1).
    """
    def analyze(text):
        return [text[i:i + n] for n in range(lo, hi + 1) for i in range(len(text) - n + 1)]
    return analyze

# Five configurations per tunable model (comparable tuning budget).
GRIDS = {
    "NB": [{"alpha": a} for a in (0.01, 0.03, 0.1, 0.3, 1.0)],
    "LR-uni": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0, 100.0)],
    "MLP-uni": [{"hidden": h} for h in ((64,), (256,), (128, 128), (256, 256), (128, 128, 128))],
    "MC1": [{"k": k} for k in (0.01, 0.03, 0.1, 0.3, 1.0)],
    # 1 state = order-free unigram model (reported separately as an ablation).
    # The first grid (2-32 states) put the validation optimum at its upper edge, so one
    # value, 64 states, was added (six configurations). 64 is again the upper edge; a
    # 128-state model is trained on clean 50-character windows only (lid_revision_hmm.py, job H6).
    "HMM": [{"n_states": s} for s in (2, 4, 8, 16, 32, 64)],
    "LR-ngram": [{"C": c} for c in (0.1, 1.0, 10.0, 100.0, 1000.0)],
    # added in the first revision: feature-matched controls for the 2 x 2 contrasts
    "LR-uni-tfidf": [{"C": c} for c in (0.1, 1.0, 10.0, 100.0, 1000.0)],  # LR-ngram's vectorizer, unigrams only
    "LR-12": [{"C": c} for c in (0.1, 1.0, 10.0, 100.0, 1000.0)],  # LR-ngram's vectorizer, 1- and 2-grams
    "MC2": [{"k": k} for k in (0.01, 0.03, 0.1, 0.3, 1.0)],  # second-order chain (character trigrams)
}
ORDER_AWARE = {"MC1", "MC2", "HMM", "LR-12", "LR-ngram"}
GENERATIVE = {"NB", "MC1", "MC2", "HMM"}


class Vocab:
    """Shared character vocabulary for all languages; unseen characters -> UNK."""

    def __init__(self, texts):
        chars = sorted(set("".join(texts)))
        self.itos = [UNK] + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, texts) -> np.ndarray:
        """Fixed-length windows -> (n, L) int array."""
        return np.array([[self.stoi.get(c, 0) for c in t] for t in texts], dtype=np.int64)


def unigram_counts(codes: np.ndarray, v: int) -> np.ndarray:
    n = codes.shape[0]
    out = np.zeros((n, v), dtype=np.float64)
    np.add.at(out, (np.repeat(np.arange(n), codes.shape[1]), codes.ravel()), 1.0)
    return out


def bigram_counts(codes: np.ndarray, v: int) -> sparse.csr_matrix:
    n, length = codes.shape
    idx = (codes[:, :-1] * v + codes[:, 1:]).ravel()
    rows = np.repeat(np.arange(n), length - 1)
    m = sparse.csr_matrix((np.ones_like(idx, dtype=np.float64), (rows, idx)), shape=(n, v * v))
    m.sum_duplicates()
    return m


# ----------------------------------------------------------------------------
# Generative sequence models
# ----------------------------------------------------------------------------
class MarkovChainClassifier:
    """First-order character Markov chain per language with add-k smoothing."""

    def __init__(self, k: float):
        self.k = k

    def fit(self, codes, y, v, classes):
        self.v, self.classes = v, list(classes)
        self.logT, self.logS = [], []
        for c in self.classes:
            cc = codes[np.asarray(y) == c]
            big = np.asarray(bigram_counts(cc, v).sum(axis=0)).reshape(v, v) + self.k
            self.logT.append(np.log(big / big.sum(axis=1, keepdims=True)).ravel())
            st = np.bincount(cc[:, 0], minlength=v) + self.k
            self.logS.append(np.log(st / st.sum()))
        return self

    def loglik(self, codes):
        b = bigram_counts(codes, self.v)
        return np.column_stack([b @ lt + ls[codes[:, 0]] for lt, ls in zip(self.logT, self.logS)])

    def predict(self, codes):
        return np.array(self.classes)[self.loglik(codes).argmax(axis=1)]


def trigram_index(codes: np.ndarray, v: int) -> np.ndarray:
    return codes[:, :-2] * v * v + codes[:, 1:-1] * v + codes[:, 2:]


class MarkovChain2Classifier:
    """Second-order character Markov chain per language with add-k smoothing.

    P(x) = P(x1 x2) * prod_t P(x_t | x_{t-2} x_{t-1}); the first two characters are
    scored with an add-k bigram start distribution. Conditional counts are kept
    sparse (dictionary of observed contexts), unseen continuations get k/(n_ctx + k V).
    """

    def __init__(self, k: float):
        self.k = k

    def fit(self, codes, y, v, classes):
        self.v, self.classes = v, list(classes)
        self.tri, self.ctx, self.start = [], [], []
        for c in self.classes:
            cc = codes[np.asarray(y) == c]
            idx = trigram_index(cc, v).ravel()
            u, n = np.unique(idx, return_counts=True)
            self.tri.append(dict(zip(u.tolist(), n.tolist())))
            ctx = (cc[:, :-2] * v + cc[:, 1:-1]).ravel()
            cu, cn = np.unique(ctx, return_counts=True)
            self.ctx.append(dict(zip(cu.tolist(), cn.tolist())))
            st = np.bincount(cc[:, 0] * v + cc[:, 1], minlength=v * v) + self.k
            self.start.append(np.log(st / st.sum()))
        return self

    def loglik(self, codes):
        v, k = self.v, self.k
        tri = trigram_index(codes, v)
        ctx = codes[:, :-2] * v + codes[:, 1:-1]
        out = np.empty((codes.shape[0], len(self.classes)))
        for j in range(len(self.classes)):
            t, cx, st = self.tri[j], self.ctx[j], self.start[j]
            num = np.vectorize(lambda a: t.get(a, 0), otypes=[float])(tri) + k
            den = np.vectorize(lambda a: cx.get(a, 0), otypes=[float])(ctx) + k * v
            out[:, j] = np.log(num / den).sum(axis=1) + st[codes[:, 0] * v + codes[:, 1]]
        return out

    def predict(self, codes):
        return np.array(self.classes)[self.loglik(codes).argmax(axis=1)]


def hmm_forward_loglik(codes, startprob, transmat, emission):
    """Batched scaled forward algorithm: log P(x | HMM) for every window."""
    n, length = codes.shape
    alpha = startprob[None, :] * emission[:, codes[:, 0]].T  # (n, S)
    scale = alpha.sum(axis=1)
    ll = np.log(scale)
    alpha /= scale[:, None]
    for t in range(1, length):
        alpha = (alpha @ transmat) * emission[:, codes[:, t]].T
        scale = alpha.sum(axis=1)
        ll += np.log(scale)
        alpha /= scale[:, None]
    return ll


def baum_welch(codes, n_states, v, seed, n_iter=200, tol=1e-6, init=None, flush=0.0):
    """Vectorised Baum-Welch for equal-length categorical sequences.

    codes: (n, L) int array. Returns (startprob, transmat, emission, loglik_trace).
    Convergence: stop when the per-symbol log-likelihood improves by < `tol`.
    This is the same EM update as hmmlearn's CategoricalHMM (validated in
    test_hmm_equivalence.py), written over the batch of windows at once.
    flush: if > 0, probabilities and forward/backward values below `flush` are set
    to exactly zero. After many iterations a large share of the parameters sits at
    the 1e-300 floor or below, and arithmetic on such (subnormal) numbers is very
    slow; flushing them changes the log-likelihood by less than rounding error. It
    is used only for the EM continuation of the convergence check (default: off).
    """
    rng = np.random.default_rng(seed)
    n, length = codes.shape
    if init is None:
        pi = rng.dirichlet(np.ones(n_states))
        A = rng.dirichlet(np.ones(n_states), size=n_states)
        uni = np.bincount(codes.ravel(), minlength=v) + 1.0
        uni /= uni.sum()
        # emission initialised around the unigram distribution, randomly perturbed
        B = uni[None, :] * rng.uniform(0.5, 1.5, size=(n_states, v))
        B /= B.sum(axis=1, keepdims=True)
    else:
        pi, A, B = (np.array(x, dtype=float) for x in init)
    onehot = sparse.csr_matrix((np.ones(n * length), (np.arange(n * length), codes.ravel())),
                               shape=(n * length, v))
    trace = []
    for _ in range(n_iter):
        if flush > 0:
            pi, A, B = (np.where(x < flush, 0.0, x) for x in (pi, A, B))
        # E-step: scaled forward-backward
        alpha = np.empty((length, n, n_states))
        c = np.empty((length, n))
        a = pi[None, :] * B[:, codes[:, 0]].T
        c[0] = a.sum(axis=1)
        alpha[0] = a / c[0][:, None]
        for t in range(1, length):
            a = (alpha[t - 1] @ A) * B[:, codes[:, t]].T
            if flush > 0:
                a[a < flush] = 0.0
            c[t] = a.sum(axis=1)
            alpha[t] = a / c[t][:, None]
        beta = np.ones((n, n_states))
        gamma = np.empty((length, n, n_states))
        gamma[length - 1] = alpha[length - 1]
        xi_sum = np.zeros((n_states, n_states))
        for t in range(length - 2, -1, -1):
            eb = B[:, codes[:, t + 1]].T * beta / c[t + 1][:, None]  # (n, S)
            if flush > 0:
                eb[eb < flush] = 0.0
            xi_sum += (alpha[t].T @ eb) * A
            beta = eb @ A.T
            gamma[t] = alpha[t] * beta
        ll = np.log(c).sum()
        trace.append(ll / (n * length))
        # M-step
        pi = gamma[0].sum(axis=0)
        pi /= pi.sum()
        A = xi_sum / xi_sum.sum(axis=1, keepdims=True)
        g = gamma.transpose(1, 0, 2).reshape(n * length, n_states)
        B = np.asarray((onehot.T @ g).T)
        B = np.maximum(B, 1e-300)
        B /= B.sum(axis=1, keepdims=True)
        if len(trace) > 1 and trace[-1] - trace[-2] < tol:
            break
    return pi, A, B, trace


class HMMClassifier:
    """One categorical HMM per language (Baum-Welch); predict max log-likelihood.

    Emission probabilities are smoothed after training (add `eps`, renormalise)
    so that a character unseen in one language never gives log-likelihood -inf.
    The trained (unsmoothed) parameters are kept in `raw`, so that the smoothing
    can be changed after training (set_eps) and the model saved and reloaded.
    With one hidden state the model reduces to an order-free unigram model.
    """

    def __init__(self, n_states: int, seed: int, n_iter: int = 200, tol: float = 1e-6,
                 eps: float = 1e-3):
        self.n_states, self.seed, self.n_iter, self.tol, self.eps = n_states, seed, n_iter, tol, eps

    def fit(self, codes, y, v, classes, inits=None):
        """inits: optional list (one per class) of (pi, A, B) starting points."""
        self.classes, self.raw, self.iters, self.traces = list(classes), [], [], []
        for i, c in enumerate(self.classes):
            cc = codes[np.asarray(y) == c]
            pi, A, B, trace = baum_welch(cc, self.n_states, v, seed=1000 * self.seed + i,
                                         n_iter=self.n_iter, tol=self.tol,
                                         init=None if inits is None else inits[i])
            self.raw.append((pi, A, B))
            self.iters.append(len(trace))
            self.traces.append(trace)
        self.set_eps(self.eps)
        return self

    def continue_em(self, codes, y, v, n_iter, flush=0.0):
        """Run `n_iter` further EM iterations from the current (unsmoothed) parameters."""
        new_raw, iters, traces = [], [], []
        for i, c in enumerate(self.classes):
            cc = codes[np.asarray(y) == c]
            pi, A, B, trace = baum_welch(cc, self.n_states, v, seed=0, n_iter=n_iter, tol=self.tol,
                                         init=self.raw[i], flush=flush)
            new_raw.append((pi, A, B))
            iters.append(len(trace))
            traces.append(trace)
        self.raw, self.iters, self.traces = new_raw, [a + b for a, b in zip(self.iters, iters)], traces
        self.set_eps(self.eps)
        return self

    def set_eps(self, eps):
        self.eps, self.models = eps, []
        for pi, A, B in self.raw:
            em = B + eps
            em /= em.sum(axis=1, keepdims=True)
            self.models.append((pi, A, em))
        return self

    def save(self, path, **extra):
        arrs = {f"{k}_{i}": x for i, r in enumerate(self.raw) for k, x in zip(("pi", "A", "B"), r)}
        np.savez_compressed(path, classes=np.array(self.classes), iters=np.array(self.iters),
                            n_states=self.n_states, seed=self.seed, **arrs, **extra)

    @classmethod
    def load(cls, path, eps=1e-3):
        z = np.load(path, allow_pickle=False)
        m = cls(int(z["n_states"]), int(z["seed"]), eps=eps)
        m.classes = [str(c) for c in z["classes"]]
        m.iters = [int(i) for i in z["iters"]]
        m.raw = [(z[f"pi_{i}"], z[f"A_{i}"], z[f"B_{i}"]) for i in range(len(m.classes))]
        return m.set_eps(eps)

    def loglik(self, codes):
        return np.column_stack([hmm_forward_loglik(codes, s, t, e) for s, t, e in self.models])

    def predict(self, codes):
        return np.array(self.classes)[self.loglik(codes).argmax(axis=1)]


# ----------------------------------------------------------------------------
# Factory
# ----------------------------------------------------------------------------
def fit_predict(name, cfg, seed, train, test, vocab, classes):
    """Train model `name` with configuration `cfg`; return predictions for `test`.

    `train` and `test` are (texts, labels) tuples of fixed-length windows.
    """
    tr_txt, tr_y = train
    te_txt, _ = test
    tr_codes, te_codes = vocab.encode(tr_txt), vocab.encode(te_txt)
    v = len(vocab)
    info = {}
    if name == "NC":
        xtr = unigram_counts(tr_codes, v)
        xte = unigram_counts(te_codes, v)
        xtr /= xtr.sum(axis=1, keepdims=True)
        xte /= xte.sum(axis=1, keepdims=True)
        pred = NearestCentroid().fit(xtr, tr_y).predict(xte)
    elif name == "NB":
        pred = MultinomialNB(alpha=cfg["alpha"]).fit(unigram_counts(tr_codes, v), tr_y).predict(
            unigram_counts(te_codes, v))
    elif name == "LR-uni":
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=cfg["C"], max_iter=3000))
        pred = clf.fit(unigram_counts(tr_codes, v), tr_y).predict(unigram_counts(te_codes, v))
    elif name == "MLP-uni":
        clf = make_pipeline(StandardScaler(),
                            MLPClassifier(hidden_layer_sizes=cfg["hidden"], early_stopping=True,
                                          max_iter=300, random_state=seed))
        pred = clf.fit(unigram_counts(tr_codes, v), tr_y).predict(unigram_counts(te_codes, v))
    elif name == "MC1":
        pred = MarkovChainClassifier(cfg["k"]).fit(tr_codes, tr_y, v, classes).predict(te_codes)
    elif name == "HMM":
        clf = HMMClassifier(cfg["n_states"], seed).fit(tr_codes, tr_y, v, classes)
        pred = clf.predict(te_codes)
        info["em_iters"] = clf.iters
    elif name == "MC2":
        pred = MarkovChain2Classifier(cfg["k"]).fit(tr_codes, tr_y, v, classes).predict(te_codes)
    elif name in ("LR-uni-tfidf", "LR-12"):
        vec = TfidfVectorizer(analyzer=char_ngrams(1, 1 if name == "LR-uni-tfidf" else 2), lowercase=False,
                              sublinear_tf=True)
        xtr = vec.fit_transform(tr_txt)
        clf = LogisticRegression(C=cfg["C"], max_iter=3000)
        pred = clf.fit(xtr, tr_y).predict(vec.transform(te_txt))
        info["n_features"] = xtr.shape[1]
    elif name == "LR-ngram":
        vec = TfidfVectorizer(analyzer=char_ngrams(1, 3), lowercase=False, sublinear_tf=True)
        xtr = vec.fit_transform(tr_txt)
        clf = LogisticRegression(C=cfg["C"], max_iter=3000)
        pred = clf.fit(xtr, tr_y).predict(vec.transform(te_txt))
        info["n_features"] = xtr.shape[1]
    else:
        raise ValueError(name)
    return np.asarray(pred), info


# ----------------------------------------------------------------------------
# A fitted model that can be applied to several test sets (used in the revision)
# ----------------------------------------------------------------------------
class Fitted:
    """A model fitted once and applied to several test sets."""

    def __init__(self, name, cfg, seed, texts, labels):
        # count features of LR-uni and MLP-uni are rescaled at test time to the training window
        # length (a no-op when training and test windows have the same length)
        import lid_data as LD  # the language order of the Markov chains
        self.name, self.ref_len = name, len(texts[0])
        self.vocab = Vocab(texts)
        v = len(self.vocab)
        codes = self.vocab.encode(texts)
        y = np.asarray(labels)
        if name == "NC":
            x = unigram_counts(codes, v)
            self.clf = NearestCentroid().fit(x / x.sum(axis=1, keepdims=True), y)
        elif name == "NB":
            self.clf = MultinomialNB(alpha=cfg["alpha"]).fit(unigram_counts(codes, v), y)
        elif name == "LR-uni":
            self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=cfg["C"], max_iter=3000)).fit(
                unigram_counts(codes, v), y)
        elif name == "MLP-uni":
            self.clf = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=tuple(cfg["hidden"]),
                                                                     early_stopping=True, max_iter=300,
                                                                     random_state=seed)).fit(
                unigram_counts(codes, v), y)
        elif name == "MC1":
            self.clf = MarkovChainClassifier(cfg["k"]).fit(codes, y, v, LD.LANGS)
        elif name == "MC2":
            self.clf = MarkovChain2Classifier(cfg["k"]).fit(codes, y, v, LD.LANGS)
        elif name in ("LR-uni-tfidf", "LR-12", "LR-ngram"):
            rng = {"LR-uni-tfidf": (1, 1), "LR-12": (1, 2), "LR-ngram": (1, 3)}[name]
            self.vec = TfidfVectorizer(analyzer=char_ngrams(*rng), lowercase=False, sublinear_tf=True)
            self.clf = LogisticRegression(C=cfg["C"], max_iter=3000).fit(self.vec.fit_transform(texts), y)
        else:
            raise ValueError(name)

    def predict(self, texts):
        v = len(self.vocab)
        if self.name in ("LR-uni-tfidf", "LR-12", "LR-ngram"):
            return self.clf.predict(self.vec.transform(texts))
        codes = self.vocab.encode(texts)
        if self.name == "NC":
            x = unigram_counts(codes, v)
            return self.clf.predict(x / x.sum(axis=1, keepdims=True))
        if self.name in ("LR-uni", "MLP-uni"):
            # counts rescaled to the training length (relative frequencies x training length)
            return self.clf.predict(unigram_counts(codes, v) * (self.ref_len / codes.shape[1]))
        if self.name == "NB":
            return self.clf.predict(unigram_counts(codes, v))
        return self.clf.predict(codes)
