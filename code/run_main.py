"""Main experiments of Paper C: tuning and all runs (5 conditions x 3 seeds x 7 models).

Usage:  CS_WORKDIR=<work_dir> python run_main.py
Reads the UD r2.19 treebanks from <work_dir>/.cache/data/ud (see shared/download_data.py),
writes results/tuning_clean50_val.csv, results/selected_hyperparameters.json and
results/results_runs.csv, and saves the test predictions of every run to
<work_dir>/.cache/paperC/preds. Runs that are already in results_runs.csv are skipped.

The published runs were made in this way from an analysis notebook, in two steps for the
HMM: its grid was first 2 to 32 states and was then extended by 64 states on validation
data alone (lid_hmm_check.py); lid_models.GRIDS now holds the extended grid, so tuning from
scratch selects 64 states directly. Baum-Welch uses one BLAS thread, as in the published runs.
"""
import json
import os
import sys
import warnings

from threadpoolctl import threadpool_limits

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import lid_data as LD  # noqa: E402
import lid_experiments as LE  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
W = os.environ["CS_WORKDIR"]
UD = os.path.join(W, ".cache", "data", "ud")
C_RES = os.path.join(os.path.dirname(CODE), "results")
os.makedirs(C_RES, exist_ok=True)
blocks = LD.load_blocks(UD)
sel = os.path.join(C_RES, "selected_hyperparameters.json")
if os.path.exists(sel):
    best = json.load(open(sel))
else:
    with threadpool_limits(1):
        best = LE.best_configs(LE.tune(blocks, os.path.join(C_RES, "tuning_clean50_val.csv")))
    json.dump(best, open(sel, "w"), indent=1)
best = {k: ({"hidden": tuple(v["hidden"])} if k == "MLP-uni" else v) for k, v in best.items()}
print(best, flush=True)
with threadpool_limits(1):
    res = LE.run_all(blocks, best, C_RES, os.path.join(W, ".cache", "paperC", "preds"))
print(res.groupby(["condition", "model"])["accuracy"].agg(["mean", "std", "count"]).round(4))
