"""CPU time of training each model of Paper C (reference setting, seed 0, one thread).

Training time is measured as process CPU time (time.process_time) with every
numerical library limited to one thread, so that it does not depend on the load
of the machine; it is the median of three repetitions. The HMM is not repeated
here: its CPU time per run is logged by lid_revision_hmm.py (hmm_revision_log.csv).
Writes results/timing.csv.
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
import json  # noqa: E402

W = os.environ["CS_WORKDIR"]
C_RES = os.path.join(os.path.dirname(CODE), "results")
fixed = json.load(open(os.path.join(C_RES, "selected_hyperparameters_revision.json")))["fixed"]
S = LE.get_sets(LD.load_blocks(os.path.join(W, ".cache", "data", "ud")), 50, "clean", 0)
rows = []
with threadpool_limits(1):
    for name in ["NC", "NB", "LR-uni", "MLP-uni", "LR-uni-tfidf", "MC1", "LR-12", "MC2", "LR-ngram"]:
        cpu = []
        for _ in range(3):
            c0 = time.process_time()
            LM.Fitted(name, fixed.get(name, {}), 0, S["train"].texts, S["train"].labels)
            cpu.append(time.process_time() - c0)
        rows.append({"model": name, "cpu_seconds": float(np.median(cpu))})
        print(name, round(rows[-1]["cpu_seconds"], 3), flush=True)
lg = pd.read_csv(os.path.join(C_RES, "hmm_revision_log.csv"))
h = lg[lg.tag.str.fullmatch(r"len50_S64_s\d")]  # the three 64-state reference models (not the chain-initialised ones)
assert len(h) == 3
rows.append({"model": "HMM", "cpu_seconds": float(h.cpu_seconds.median())})
h128 = lg[lg.tag.str.fullmatch(r"len50_S128_s\d")]  # the 128-state models of the second revision
if len(h128) == 3:
    rows.append({"model": "HMM-128", "cpu_seconds": float(h128.cpu_seconds.median())})
pd.DataFrame(rows).to_csv(os.path.join(C_RES, "timing.csv"), index=False)
print(pd.DataFrame(rows))
