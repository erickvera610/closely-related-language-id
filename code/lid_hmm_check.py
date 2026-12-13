"""HMM checks of the first version of Paper C, run after the first grid put the HMM optimum at its edge.

1. Grid extension: the first grid (2, 4, 8, 16, 32 states) selected 32, its upper
   edge. One value, 64 states, is added (six configurations in all, as in
   lid_models.GRIDS and in the design table of the article) and scored on the
   same clean 50-character validation windows (seed 0) as the others, with the
   emission floor 1e-3 of the first version.
2. EM convergence: with 8 or more states every language model reached the
   200-iteration cap. For 32 states (seed 0) EM is continued to 1,000
   iterations and validation and test accuracy are recorded every 200.
Writes results/hmm_grid_extension_val.csv and results/hmm_convergence.csv; both
are kept as a record of the first version. The revision repeats the convergence
check for the 64-state models with three seeds (lid_hmm_convergence.py).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

CODE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_C_DIR"], "code")
sys.path.insert(0, CODE)
import lid_data as LD  # noqa: E402
import lid_experiments as LE  # noqa: E402
import lid_models as LM  # noqa: E402

W = os.environ["CS_WORKDIR"]
UD = os.path.join(W, ".cache", "data", "ud")
C_RES = os.path.join(os.path.dirname(CODE), "results")
blocks = LD.load_blocks(UD)

sets = LE.get_sets(blocks, 50, "clean", seed=0)
vocab = LM.Vocab(sets["train"].texts)
v = len(vocab)
tr_codes = vocab.encode(sets["train"].texts)
va_codes = vocab.encode(sets["val"].texts)
te_codes = vocab.encode(sets["test"].texts)
y_tr = np.array(sets["train"].labels)
y_va = np.array(sets["val"].labels)
y_te = np.array(sets["test"].labels)


def predict(models, codes, eps=1e-3):
    ll = []
    for pi, A, B in models:
        em = B + eps
        em /= em.sum(axis=1, keepdims=True)
        ll.append(LM.hmm_forward_loglik(codes, pi, A, em))
    return np.array(LD.LANGS)[np.column_stack(ll).argmax(axis=1)]


with threadpool_limits(1):
    # 1. grid extension: 64 states on validation
    ext_csv = os.path.join(C_RES, "hmm_grid_extension_val.csv")
    if not os.path.exists(ext_csv):
        t0 = time.time()
        pred, info = LM.fit_predict("HMM", {"n_states": 64}, 0, (sets["train"].texts, sets["train"].labels),
                                    (sets["val"].texts, sets["val"].labels), vocab, LD.LANGS)
        pd.DataFrame([{"model": "HMM", "config": json.dumps({"n_states": 64}),
                       "val_acc": float(np.mean(pred == y_va)), "seconds": time.time() - t0,
                       "info": json.dumps(info)}]).to_csv(ext_csv, index=False)
        print("HMM 64 val", round(float(np.mean(pred == y_va)), 4), round(time.time() - t0), "s", flush=True)

    # 2. EM convergence for 32 states, seed 0
    conv_csv = os.path.join(C_RES, "hmm_convergence.csv")
    if not os.path.exists(conv_csv):
        params = [None] * len(LD.LANGS)
        rows, t0 = [], time.time()
        for it in (200, 400, 600, 800, 1000):
            models, lls = [], []
            for i, lang in enumerate(LD.LANGS):
                cc = tr_codes[y_tr == lang]
                pi, A, B, trace = LM.baum_welch(cc, 32, v, seed=1000 * 0 + i, n_iter=200, tol=0.0,
                                                init=params[i])
                params[i] = (pi, A, B)
                models.append((pi, A, B))
                lls.append(trace[-1])
            rows.append({"n_states": 32, "iterations": it,
                         "val_acc": float(np.mean(predict(models, va_codes) == y_va)),
                         "test_acc": float(np.mean(predict(models, te_codes) == y_te)),
                         "mean_train_loglik_per_symbol": float(np.mean(lls)), "seconds": time.time() - t0})
            print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(conv_csv, index=False)
print(pd.read_csv(os.path.join(C_RES, "hmm_grid_extension_val.csv")))
print(pd.read_csv(os.path.join(C_RES, "hmm_convergence.csv")).round(4))
