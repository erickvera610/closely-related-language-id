"""Equivalence test: the batched Baum-Welch of lid_models.py against hmmlearn.

Both implementations start from the same parameters and run the same number of
EM iterations on the same synthetic categorical sequences (equal length, as the
character windows); the per-symbol log-likelihood trajectories and the final
parameters must agree to numerical precision.

Run:  python code/test_hmm_equivalence.py      (or: pytest code/test_hmm_equivalence.py)
"""
import os
import sys

import numpy as np
from hmmlearn.hmm import CategoricalHMM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lid_models as LM  # noqa: E402


def run_case(n_states=6, v=12, n=300, length=30, n_iter=15, seed=7):
    rng = np.random.default_rng(seed)
    # synthetic data from a random HMM
    pi0 = rng.dirichlet(np.ones(n_states))
    A0 = rng.dirichlet(np.ones(n_states) * 0.5, size=n_states)
    B0 = rng.dirichlet(np.ones(v) * 0.5, size=n_states)
    codes = np.empty((n, length), dtype=np.int64)
    for i in range(n):
        s = rng.choice(n_states, p=pi0)
        for t in range(length):
            codes[i, t] = rng.choice(v, p=B0[s])
            s = rng.choice(n_states, p=A0[s])
    # common starting point
    pi = rng.dirichlet(np.ones(n_states))
    A = rng.dirichlet(np.ones(n_states), size=n_states)
    B = rng.dirichlet(np.ones(v), size=n_states)
    ours_pi, ours_A, ours_B, trace = LM.baum_welch(codes, n_states, v, seed=0, n_iter=n_iter, tol=-np.inf,
                                                   init=(pi, A, B))
    # hmmlearn, one EM iteration per call so that the whole log-likelihood trajectory is recorded
    ref = CategoricalHMM(n_components=n_states, n_iter=1, tol=-np.inf, init_params="", params="ste",
                         implementation="scaling")
    ref.n_features = v
    ref.startprob_, ref.transmat_, ref.emissionprob_ = pi.copy(), A.copy(), B.copy()
    ref_trace = []
    for _ in range(n_iter):
        ref.fit(codes.reshape(-1, 1), lengths=[length] * n)
        ref_trace.append(ref.monitor_.history[-1] / (n * length))  # log-likelihood before this M-step
    ref_trace = np.array(ref_trace)
    ours = np.array(trace)
    k = min(len(ours), len(ref_trace))
    return {"trace_max_abs_diff": float(np.max(np.abs(ours[-k:] - ref_trace[-k:]))),
            "startprob_max_abs_diff": float(np.max(np.abs(ours_pi - ref.startprob_))),
            "transmat_max_abs_diff": float(np.max(np.abs(ours_A - ref.transmat_))),
            "emission_max_abs_diff": float(np.max(np.abs(ours_B - ref.emissionprob_))),
            "iterations": k}


def test_hmm_equivalence():
    for seed in (1, 2, 3):
        r = run_case(seed=seed)
        assert r["trace_max_abs_diff"] < 1e-10, r
        assert max(r["startprob_max_abs_diff"], r["transmat_max_abs_diff"], r["emission_max_abs_diff"]) < 1e-8, r


if __name__ == "__main__":
    worst = {}
    for seed in (1, 2, 3):
        r = run_case(seed=seed)
        print(seed, r)
        for key, val in r.items():
            worst[key] = max(worst.get(key, 0), val)
    test_hmm_equivalence()
    print("equivalence test passed; largest differences:", worst)
