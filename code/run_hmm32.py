"""The 32-state HMM runs of the first version of Paper C (emission floor 1e-3).

The first HMM grid ran from 2 to 32 states and selected 32, so the first main
runs used 32 states in every condition; they were made before the grid was
extended to 64 states and are reported in the appendix table of the HMMs in
every condition. lid_models.GRIDS now holds the extended grid, so run_main.py
selects 64 states; this script makes the 32-state runs explicitly.

Usage:  CS_WORKDIR=<work_dir> python code/run_hmm32.py
        CS_WORKDIR=<work_dir> HMM32_VERIFY=len20:0 python code/run_hmm32.py
Writes results/results_runs_hmm32.csv and the predictions
<work_dir>/.cache/paperC/preds/pred_<condition>_s<seed>_HMM32.npz; runs that are
already in the CSV are skipped. With HMM32_VERIFY=<condition>:<seed> one run is
made again without writing anything and its predictions are compared with the
saved file.
"""
import os
import sys

import numpy as np
from threadpoolctl import threadpool_limits

CODE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_C_DIR"], "code")
sys.path.insert(0, CODE)
import lid_data as LD  # noqa: E402
import lid_experiments as LE  # noqa: E402
import lid_models as LM  # noqa: E402

W = os.environ["CS_WORKDIR"]
C_RES = os.path.join(os.path.dirname(CODE), "results")
PRED = os.path.join(W, ".cache", "paperC", "preds")
blocks = LD.load_blocks(os.path.join(W, ".cache", "data", "ud"))
CFG = {"n_states": 32}
verify = os.environ.get("HMM32_VERIFY")
with threadpool_limits(1):
    if verify:
        cond, seed = verify.split(":")
        seed = int(seed)
        _, length, kind = [c for c in LE.CONDITIONS if c[0] == cond][0]
        sets = LE.get_sets(blocks, length, kind, seed)
        vocab = LM.Vocab(sets["train"].texts)
        pred, info = LM.fit_predict("HMM", CFG, seed, (sets["train"].texts, sets["train"].labels),
                                    (sets["test"].texts, sets["test"].labels), vocab, LD.LANGS)
        saved = np.load(os.path.join(PRED, f"pred_{cond}_s{seed}_HMM32.npz"))
        same = float(np.mean(saved["pred"].astype(str) == np.asarray(pred).astype(str)))
        print(f"verify {cond} seed {seed}: accuracy {np.mean(np.asarray(pred) == np.array(sets['test'].labels)):.4f}, "
              f"share of predictions identical to the saved file {same:.4f}, EM iterations {info['em_iters']}")
        assert same == 1.0
    else:
        res = LE.run_all(blocks, {"HMM": CFG}, C_RES, PRED, models=["HMM"], res_name="results_runs_hmm32.csv",
                         pred_tag={"HMM": "HMM32"})
        print(res.groupby("condition").accuracy.agg(["mean", "std", "count"]).round(4))
