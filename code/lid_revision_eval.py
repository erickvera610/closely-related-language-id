"""Runs added in the first revision of Paper C (all models except the HMM; the
HMM is trained in lid_revision_hmm.py and evaluated from its saved parameters
in lid_revision_hmm_eval.py).

1. Feature-matched controls (tuned like every other model, five configurations on
   the clean 50-character validation windows of seed 0): logistic regression on
   TF-IDF character unigrams (LR-uni-tfidf) and on 1- and 2-grams (LR-12), both with
   LR-ngram's vectorizer settings, and a second-order Markov chain (MC2). Main runs
   in every condition and seed.
2. Per-condition re-tuning: every tunable model is re-tuned on the validation
   windows of each condition (seed 0) and tested with all seeds.
3. Settings with the clean-text hyperparameters, all trained on clean 50-character
   windows unless stated:
     lenctrl  tested on the 20- and 100-character test windows (training fixed);
              count features of LR-uni and MLP-uni are rescaled to 50 characters
     shift    tested on diacritic-free (stripped) and transliterated test windows
     mix      trained on a 50/50 mixture of clean and stripped windows, tested on
              clean and stripped test windows
     translit retrained and tested on the transliteration variant (translit50)
     xsource  tested on 50-character windows from other UD r2.19 treebanks
              (PUD: es, pt, cs; GSD: es, pt; FicTree: cs) and on the in-source test
              windows of the same languages
Every run stores its test predictions with the block of each window, for the
cluster bootstrap. Writes results/results_runs_revision.csv,
results/tuning_revision.csv and results/selected_hyperparameters_revision.json.
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

CODE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_C_DIR"], "code")
sys.path.insert(0, CODE)
import lid_data as LD  # noqa: E402
import lid_experiments as LE  # noqa: E402
import lid_models as LM  # noqa: E402

warnings.filterwarnings("ignore")
W = os.environ["CS_WORKDIR"]
UD = os.path.join(W, ".cache", "data", "ud")
UDX = os.path.join(W, ".cache", "data", "ud_extra")
C_RES = os.path.join(os.path.dirname(CODE), "results")
PRED = os.path.join(W, ".cache", "paperC", "preds_rev")
os.makedirs(PRED, exist_ok=True)
RUNS = os.path.join(C_RES, "results_runs_revision.csv")
TUNE = os.path.join(C_RES, "tuning_revision.csv")
SEL = os.path.join(C_RES, "selected_hyperparameters_revision.json")
SEEDS = [0, 1, 2]
NEW = ["MC2", "LR-uni-tfidf", "LR-12"]
TUNABLE = ["NB", "LR-uni", "MLP-uni", "MC1", "MC2", "LR-uni-tfidf", "LR-12", "LR-ngram"]
ALL = ["NC"] + TUNABLE
blocks = LD.load_blocks(UD)
tblocks = LD.transform_blocks(blocks, "translit")
XSRC = {"pud": {"es": "es_pud", "pt": "pt_pud", "cs": "cs_pud"},
        "gsd": {"es": "es_gsd", "pt": "pt_gsd"},
        "fictree": {"cs": "cs_fictree"}}


Fitted = LM.Fitted  # defined in lid_models.py


def sets_for(cond, seed):
    if cond in ("len20", "len50", "len100", "nodiac50", "shuffle50"):
        _, length, kind = [c for c in LE.CONDITIONS if c[0] == cond][0]
        return LE.get_sets(blocks, length, kind, seed)
    if cond == "mix50":
        return LD.mix_nodiac(LE.get_sets(blocks, 50, "clean", seed), seed)
    if cond == "translit50":
        return LD.build_windows(tblocks, 50, LD.N_PER_LANG, seed=seed)
    raise ValueError(cond)


done = set()
if os.path.exists(RUNS):
    prev = pd.read_csv(RUNS)
    done = set(zip(prev.setting, prev.train_cond, prev.test_set, prev.seed, prev.model))


def record(setting, train_cond, test_set, seed, model, cfg, ws, pred, secs, extra=None):
    y = np.array(ws.labels)
    pred = np.asarray(pred)
    row = {"setting": setting, "train_cond": train_cond, "test_set": test_set, "seed": seed, "model": model,
           "config": json.dumps(cfg), "accuracy": float(np.mean(pred == y)), "n": len(y), "seconds": secs}
    langs = [l for l in LD.LANGS if l in set(y)]
    for lang in langs:
        tp = np.sum((pred == lang) & (y == lang))
        fp = np.sum((pred == lang) & (y != lang))
        fn = np.sum((pred != lang) & (y == lang))
        row[f"f1_{lang}"] = 2 * tp / max(2 * tp + fp + fn, 1)
    row["macro_f1"] = float(np.mean([row[f"f1_{l}"] for l in langs]))
    if extra:
        row.update(extra)
    pd.DataFrame([row]).to_csv(RUNS, mode="a", header=not os.path.exists(RUNS), index=False)
    np.savez_compressed(os.path.join(PRED, f"{setting}__{train_cond}__{test_set}__s{seed}__{model}.npz"),
                        y=y, pred=pred, blocks=np.asarray(ws.blocks))


def tune_on(sets, models):
    rows = []
    tr, va = sets["train"], sets["val"]
    for name in models:
        for cfg in LM.GRIDS[name]:
            t0 = time.time()
            m = Fitted(name, cfg, 0, tr.texts, tr.labels)
            acc = float(np.mean(np.asarray(m.predict(va.texts)) == np.array(va.labels)))
            rows.append({"model": name, "config": json.dumps(cfg), "val_acc": acc, "seconds": time.time() - t0})
    df = pd.DataFrame(rows)
    best = {}
    for name, g in df.groupby("model", sort=False):
        best[name] = json.loads(g.iloc[int(np.argmax(g["val_acc"].values))]["config"])
    return df, best


t0 = time.time()
with threadpool_limits(1):
    # ---------------------------------------------------------------- 1. tuning
    sel = json.load(open(SEL)) if os.path.exists(SEL) else {}
    old = json.load(open(os.path.join(C_RES, "selected_hyperparameters.json")))
    if "fixed" not in sel:
        df, best_new = tune_on(sets_for("len50", 0), NEW)
        df.assign(condition="len50").to_csv(TUNE, mode="a", header=not os.path.exists(TUNE), index=False)
        sel["fixed"] = {**{k: v for k, v in old.items() if k != "HMM"}, **best_new}
        json.dump(sel, open(SEL, "w"), indent=1)
    fixed = sel["fixed"]
    print("fixed configurations", fixed, round(time.time() - t0), "s", flush=True)
    # ---------------------------------------------------------------- 2. per-condition re-tuning
    for cond in ["len20", "len50", "len100", "nodiac50", "shuffle50", "translit50"]:
        key = f"retuned@{cond}"
        if key not in sel:
            df, best = tune_on(sets_for(cond, 0), TUNABLE)
            df.assign(condition=cond).to_csv(TUNE, mode="a", header=False, index=False)
            sel[key] = {**best, "NC": {}}
            json.dump(sel, open(SEL, "w"), indent=1)
        print(cond, "re-tuned", sel[key], round(time.time() - t0), "s", flush=True)
    # ---------------------------------------------------------------- 3. runs
    for seed in SEEDS:
        S = {c: sets_for(c, seed) for c in ["len20", "len50", "len100", "nodiac50", "shuffle50", "translit50", "mix50"]}
        xsrc = {}
        for src, langs in XSRC.items():
            bl = LD.load_blocks_from({lang: os.path.join(UDX, tb, f"{tb}-ud-test.conllu") for lang, tb in langs.items()})
            xsrc[src] = LD.sample_windows(bl, 50, 400, seed)
        insrc = LD.WindowSet(*[list(x) for x in zip(*[(t, l, b) for t, l, b in zip(S["len50"]["test"].texts,
                                                                                        S["len50"]["test"].labels,
                                                                                        S["len50"]["test"].blocks)
                                                       if l in ("es", "pt", "cs")])])
        for model in ALL:
            # fixed-configuration runs: new models in the six retrained conditions; every model in translit50
            for cond in ["len20", "len50", "len100", "nodiac50", "shuffle50", "translit50"]:
                if (model in NEW or cond == "translit50") and ("main", cond, cond, seed, model) not in done:
                    t1 = time.time()
                    m = Fitted(model, fixed.get(model, {}), seed, S[cond]["train"].texts, S[cond]["train"].labels)
                    record("main", cond, cond, seed, model, fixed.get(model, {}), S[cond]["test"],
                           m.predict(S[cond]["test"].texts), time.time() - t1)
            # re-tuned runs
            for cond in ["len20", "len50", "len100", "nodiac50", "shuffle50", "translit50"]:
                cfg = sel[f"retuned@{cond}"].get(model, {})
                if ("retuned", cond, cond, seed, model) not in done:
                    t1 = time.time()
                    m = Fitted(model, cfg, seed, S[cond]["train"].texts, S[cond]["train"].labels)
                    record("retuned", cond, cond, seed, model, cfg, S[cond]["test"],
                           m.predict(S[cond]["test"].texts), time.time() - t1)
            # trained on clean 50-character windows, several test sets
            cfg = fixed.get(model, {})
            todo = {"lenctrl": ["len20", "len50", "len100"], "shift": ["nodiac50", "translit50"],
                    "xsource": ["insrc", "pud", "gsd", "fictree"]}
            if any((st, "len50", ts, seed, model) not in done for st, tss in todo.items() for ts in tss):
                t1 = time.time()
                m = Fitted(model, cfg, seed, S["len50"]["train"].texts, S["len50"]["train"].labels)
                secs = time.time() - t1
                for ts in todo["lenctrl"]:
                    record("lenctrl", "len50", ts, seed, model, cfg, S[ts]["test"], m.predict(S[ts]["test"].texts), secs)
                for ts in todo["shift"]:
                    record("shift", "len50", ts, seed, model, cfg, S[ts]["test"], m.predict(S[ts]["test"].texts), secs)
                record("xsource", "len50", "insrc", seed, model, cfg, insrc, m.predict(insrc.texts), secs)
                for src, ws in xsrc.items():
                    record("xsource", "len50", src, seed, model, cfg, ws, m.predict(ws.texts), secs)
            # mixture training
            if any(("mix", "mix50", ts, seed, model) not in done for ts in ("len50", "nodiac50")):
                t1 = time.time()
                m = Fitted(model, cfg, seed, S["mix50"]["train"].texts, S["mix50"]["train"].labels)
                secs = time.time() - t1
                for ts in ("len50", "nodiac50"):
                    record("mix", "mix50", ts, seed, model, cfg, S[ts]["test"], m.predict(S[ts]["test"].texts), secs)
            print("seed", seed, model, "done", round(time.time() - t0), "s", flush=True)
print("ALL DONE", round(time.time() - t0), "s")
