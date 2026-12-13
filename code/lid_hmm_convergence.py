"""EM convergence check for the reported 64-state HMMs (first revision of Paper C).

Every 64-state model stops at the cap of 200 EM iterations. For the reference
setting (clean 50-character windows, seeds 0-2) EM is continued from the saved
parameters to 400 and 600 iterations, and the models are saved for evaluation
(lid_revision_hmm_eval.py). In the continuation, values below 1e-290 are flushed
to zero (lid_models.baum_welch, argument flush), because arithmetic on the
subnormal numbers that accumulate after many iterations is very slow. The first
block checks that flushing leaves the EM trajectory unchanged: five iterations
from the saved seed-0 model with and without flushing.
Models: <CS_WORKDIR>/.cache/paperC/hmm_params/len50_S64_s<seed>_it<400|600>.npz;
log rows are appended to results/hmm_revision_log.csv, the trace of the per-symbol
training log-likelihood to results/hmm_convergence_rev.csv.
"""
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
OUT = os.path.join(W, ".cache", "paperC", "hmm_params")
C_RES = os.path.join(os.path.dirname(CODE), "results")
LOG = os.path.join(C_RES, "hmm_revision_log.csv")
FLUSH = 1e-290
blocks = LD.load_blocks(os.path.join(W, ".cache", "data", "ud"))
rows = []
with threadpool_limits(1):
    # 1. flushing does not change the EM trajectory (seed 0, first language, five iterations)
    sets = LE.get_sets(blocks, 50, "clean", 0)
    vocab = LM.Vocab(sets["train"].texts)
    codes = vocab.encode(sets["train"].texts)
    y = np.array(sets["train"].labels)
    base = LM.HMMClassifier.load(os.path.join(OUT, "len50_S64_s0.npz"))
    cc = codes[y == base.classes[0]]
    r0 = LM.baum_welch(cc, 64, len(vocab), seed=0, n_iter=5, tol=-np.inf, init=base.raw[0])
    r1 = LM.baum_welch(cc, 64, len(vocab), seed=0, n_iter=5, tol=-np.inf, init=base.raw[0], flush=FLUSH)
    print("flush check: max |difference| of the log-likelihood trace", float(np.max(np.abs(np.array(r0[3]) - np.array(r1[3])))),
          "| of the parameters", max(float(np.max(np.abs(a - b))) for a, b in zip(r0[:3], r1[:3])), flush=True)
    # 2. continuation to 400 and 600 iterations
    for seed in (0, 1, 2):
        sets = LE.get_sets(blocks, 50, "clean", seed)
        vocab = LM.Vocab(sets["train"].texts)
        codes = vocab.encode(sets["train"].texts)
        clf = LM.HMMClassifier.load(os.path.join(OUT, f"len50_S64_s{seed}.npz"))
        for total in (400, 600):
            tag = f"len50_S64_s{seed}_it{total}"
            path = os.path.join(OUT, tag + ".npz")
            if os.path.exists(path):
                clf = LM.HMMClassifier.load(path)
                continue
            t0, c0 = time.time(), time.process_time()
            clf.continue_em(codes, sets["train"].labels, len(vocab), 200, flush=FLUSH)
            clf.save(path, itos=np.array(vocab.itos), cond="len50")
            pd.DataFrame([{"tag": tag, "cond": "len50", "n_states": 64, "seed": seed, "wall_seconds": time.time() - t0,
                           "cpu_seconds": time.process_time() - c0, "em_iters": "|".join(map(str, clf.iters)),
                           "vocab_size": len(vocab)}]).to_csv(LOG, mode="a", header=False, index=False)
            for lang, tr in zip(clf.classes, clf.traces):
                rows.append({"seed": seed, "iterations": total, "lang": lang, "loglik_first": tr[0], "loglik_last": tr[-1],
                             "iterations_run": len(tr)})
            print(tag, "done", round(time.time() - t0), "s wall; iterations", clf.iters, "| mean per-symbol log-likelihood",
                  round(float(np.mean([t[-1] for t in clf.traces])), 5), flush=True)
out = os.path.join(C_RES, "hmm_convergence_rev.csv")
pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
print("CONVERGENCE DONE")
