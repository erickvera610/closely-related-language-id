"""Experiment driver for Paper C (closely related language identification).

Reference setting: clean 50-character windows. Each analysis changes one
factor at a time from that reference:
  * input length: 20, 50, 100 characters (clean)
  * diacritic removal at 50 characters (applied to train, validation and test)
  * character shuffling within each window at 50 characters (train, val, test)
Hyperparameters are selected once, on clean 50-character validation windows
(seed 0), and reused for every condition and seed.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import lid_data as LD
import lid_models as LM

MODELS = ["NC", "NB", "LR-uni", "MLP-uni", "MC1", "HMM", "LR-ngram"]
CONDITIONS = [("len20", 20, "clean"), ("len50", 50, "clean"), ("len100", 100, "clean"),
              ("nodiac50", 50, "nodiac"), ("shuffle50", 50, "shuffle")]
SEEDS = [0, 1, 2]


def get_sets(blocks, length, kind, seed):
    sets = LD.build_windows(blocks, length, LD.N_PER_LANG, seed=seed)
    return LD.transform(sets, kind, seed)


def tune(blocks, out_csv):
    """Five configurations per model, scored on clean 50-char validation windows."""
    sets = get_sets(blocks, 50, "clean", seed=0)
    vocab = LM.Vocab(sets["train"].texts)
    tr = (sets["train"].texts, sets["train"].labels)
    va = (sets["val"].texts, sets["val"].labels)
    rows = []
    for name in MODELS:
        grid = LM.GRIDS.get(name, [{}])
        for cfg in grid:
            t0 = time.time()
            pred, info = LM.fit_predict(name, cfg, 0, tr, va, vocab, LD.LANGS)
            rows.append({"model": name, "config": json.dumps(cfg), "val_acc": accuracy_score(va[1], pred),
                         "seconds": time.time() - t0, "info": json.dumps(info)})
            print(name, cfg, round(rows[-1]["val_acc"], 4), round(rows[-1]["seconds"], 1), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


def best_configs(tune_df):
    best = {}
    for name, g in tune_df.groupby("model", sort=False):
        # first configuration reaching the maximum (grids are ordered simple -> complex)
        row = g.iloc[int(np.argmax(g["val_acc"].values))]
        best[name] = json.loads(row["config"])
    return best


def run_all(blocks, best, out_dir, pred_dir, conditions=CONDITIONS, seeds=SEEDS, models=MODELS,
            res_name="results_runs.csv", pred_tag=None):
    """Train/test every model in every condition and seed; append results to CSV.

    Per-window predictions go to `pred_dir` (npz), one file per run. `res_name` and `pred_tag`
    (model name -> name used in the prediction files) let a variant of a model, such as the
    32-state HMM of run_hmm32.py, be stored next to the main runs.
    """
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    res_csv = os.path.join(out_dir, res_name)
    done = set()
    if os.path.exists(res_csv):
        prev = pd.read_csv(res_csv)
        done = set(zip(prev["condition"], prev["seed"], prev["model"]))
    for seed in seeds:
        for cond, length, kind in conditions:
            sets = get_sets(blocks, length, kind, seed)
            vocab = LM.Vocab(sets["train"].texts)
            tr = (sets["train"].texts, sets["train"].labels)
            te = (sets["test"].texts, sets["test"].labels)
            for name in models:
                if (cond, seed, name) in done:
                    continue
                t0 = time.time()
                cfg = best.get(name, {})
                pred, info = LM.fit_predict(name, cfg, seed, tr, te, vocab, LD.LANGS)
                y = np.array(te[1])
                cm = confusion_matrix(y, pred, labels=LD.LANGS)
                f1s = f1_score(y, pred, labels=LD.LANGS, average=None)
                row = {"condition": cond, "length": length, "kind": kind, "seed": seed, "model": name,
                       "config": json.dumps(cfg), "accuracy": accuracy_score(y, pred),
                       "macro_f1": f1_score(y, pred, average="macro"),
                       "seconds": time.time() - t0, "vocab_size": len(vocab), "info": json.dumps(info)}
                for lang, f in zip(LD.LANGS, f1s):
                    row[f"f1_{lang}"] = f
                # within-pair confusion: errors that go to the sister language
                sister = {a: b for p in LD.PAIRS for a, b in (p, p[::-1])}
                err = pred != y
                row["n_errors"] = int(err.sum())
                row["within_pair_errors"] = int(sum(1 for t, p in zip(y[err], pred[err]) if sister[t] == p))
                pd.DataFrame([row]).to_csv(res_csv, mode="a", header=not os.path.exists(res_csv), index=False)
                np.savez_compressed(os.path.join(pred_dir, f"pred_{cond}_s{seed}_{(pred_tag or {}).get(name, name)}.npz"),
                                    y=y, pred=np.asarray(pred), cm=cm)
                print(cond, seed, name, round(row["accuracy"], 4), round(row["seconds"], 1), flush=True)
    return pd.read_csv(res_csv)
