"""Exact shuffling for the TF-IDF models (first revision of Paper C).

scikit-learn's character analyzer merges runs of whitespace before it extracts
n-grams. Runs of spaces occur only in shuffled windows, so the earlier runs of
LR-1, LR-12 and LR-123 on shuffled windows saw slightly different unigram counts
from the original windows. lid_models.char_ngrams does not merge spaces; on every
other condition it yields the same features as before (checked below). This
script redoes, for the shuffled condition only, the re-tuning and the runs with
fixed and re-tuned hyperparameters of the three TF-IDF models. The first-version
LR-ngram rows for shuffled windows in results_runs.csv are superseded by these.
Updates results/tuning_revision.csv, results/selected_hyperparameters_revision.json,
results/results_runs_revision.csv and the saved predictions.
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

CODE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_C_DIR"], "code")
sys.path.insert(0, CODE)
import lid_data as LD  # noqa: E402
import lid_experiments as LE  # noqa: E402
import lid_models as LM  # noqa: E402

warnings.filterwarnings("ignore")
W = os.environ["CS_WORKDIR"]
C_RES = os.path.join(os.path.dirname(CODE), "results")
PRED = os.path.join(W, ".cache", "paperC", "preds_rev")
RUNS = os.path.join(C_RES, "results_runs_revision.csv")
TUNE = os.path.join(C_RES, "tuning_revision.csv")
SEL = os.path.join(C_RES, "selected_hyperparameters_revision.json")
MODELS = ["LR-uni-tfidf", "LR-12", "LR-ngram"]
COND, SEEDS = "shuffle50", [0, 1, 2]
blocks = LD.load_blocks(os.path.join(W, ".cache", "data", "ud"))


def fit_pred(name, cfg, seed, S, split):
    m = LM.Fitted(name, cfg, seed, S["train"].texts, S["train"].labels)
    return np.asarray(m.predict(S[split].texts))


tune, sel, runs = pd.read_csv(TUNE), json.load(open(SEL)), pd.read_csv(RUNS)
t0 = time.time()
new_runs = []
with threadpool_limits(1):
    # check: unchanged features, hence unchanged predictions, on windows without adjacent spaces
    S50 = LE.get_sets(blocks, 50, "clean", 0)
    for name in ("LR-uni-tfidf", "LR-12"):
        p = fit_pred(name, sel["fixed"][name], 0, S50, "test")
        old = np.load(os.path.join(PRED, f"main__len50__len50__s0__{name}.npz"))["pred"]
        assert (p == old).all(), f"{name}: predictions changed on clean windows"
    print("clean windows: predictions of LR-1 and LR-12 identical to the earlier runs", flush=True)
    # 1. re-tuning on the shuffled validation windows (seed 0), with the edge-extension rule of the second pass
    S0 = LE.get_sets(blocks, 50, "shuffle", 0)
    yv = np.array(S0["val"].labels)
    tune = tune[~(tune.condition.eq(COND) & tune.model.isin(MODELS))]
    rows = []
    for name in MODELS:
        vals = {}

        def score(C, ext):
            t1 = time.time()
            vals[C] = float(np.mean(fit_pred(name, {"C": C}, 0, S0, "val") == yv))
            rows.append({"model": name, "config": json.dumps({"C": C}), "val_acc": vals[C],
                         "seconds": time.time() - t1, "condition": COND, "extended": ext})

        for cfg in LM.GRIDS[name]:
            score(cfg["C"], 0)
        for _ in range(4):
            top = max(vals.values())
            best = min(c for c in vals if round(vals[c], 6) == round(top, 6))  # ties: the smaller C
            order = sorted(vals)
            if best not in (order[0], order[-1]):
                break
            nb = order[1] if best == order[0] else order[-2]
            if 100 * (vals[best] - vals[nb]) <= 0.1:
                break
            score(best / 10 if best == order[0] else best * 10, 1)
        top = max(vals.values())
        best = min(c for c in vals if round(vals[c], 6) == round(top, 6))
        sel[f"retuned@{COND}"][name] = {"C": float(best)}
        print(name, {c: round(100 * a, 2) for c, a in sorted(vals.items())}, "->", best, round(time.time() - t0), "s",
              flush=True)
    tune = pd.concat([tune, pd.DataFrame(rows)], ignore_index=True)
    tune.to_csv(TUNE, index=False)
    json.dump(sel, open(SEL, "w"), indent=1)
    # 2. runs with fixed and re-tuned hyperparameters
    runs = runs[~(runs.setting.isin(["main", "retuned"]) & runs.train_cond.eq(COND) & runs.model.isin(MODELS))]
    for seed in SEEDS:
        S = LE.get_sets(blocks, 50, "shuffle", seed)
        y = np.array(S["test"].labels)
        for setting, cfgs in (("main", sel["fixed"]), ("retuned", sel[f"retuned@{COND}"])):
            for name in MODELS:
                t1 = time.time()
                pred = fit_pred(name, cfgs[name], seed, S, "test")
                row = {"setting": setting, "train_cond": COND, "test_set": COND, "seed": seed, "model": name,
                       "config": json.dumps(cfgs[name]), "accuracy": float(np.mean(pred == y)), "n": len(y),
                       "seconds": time.time() - t1}
                for lang in LD.LANGS:
                    tp = np.sum((pred == lang) & (y == lang))
                    fp = np.sum((pred == lang) & (y != lang))
                    fn = np.sum((pred != lang) & (y == lang))
                    row[f"f1_{lang}"] = 2 * tp / max(2 * tp + fp + fn, 1)
                row["macro_f1"] = float(np.mean([row[f"f1_{l}"] for l in LD.LANGS]))
                new_runs.append(row)
                np.savez_compressed(os.path.join(PRED, f"{setting}__{COND}__{COND}__s{seed}__{name}.npz"),
                                    y=y, pred=pred, blocks=np.asarray(S["test"].blocks))
        print("seed", seed, "done", round(time.time() - t0), "s", flush=True)
    # LR-1 must now equal itself on the unshuffled windows (same unigram counts)
    for seed in SEEDS:
        a = np.load(os.path.join(PRED, f"main__{COND}__{COND}__s{seed}__LR-uni-tfidf.npz"))["pred"]
        b = np.load(os.path.join(PRED, f"main__len50__len50__s{seed}__LR-uni-tfidf.npz"))["pred"]
        print("LR-1, seed", seed, "identical predictions on shuffled and original windows:", bool((a == b).all()))
out = pd.concat([runs, pd.DataFrame(new_runs)[runs.columns]], ignore_index=True)
out.to_csv(RUNS, index=False)
print(pd.DataFrame(new_runs).groupby(["setting", "model"]).accuracy.mean().round(4))
print("ALL DONE", round(time.time() - t0), "s")
