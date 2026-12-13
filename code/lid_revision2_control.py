"""Czech/Slovak control of the second revision (Paper C).

The official split of UD_Slovak-SNK trains on literary and other texts and tests
on Wikipedia text, and the validation and test files of UD_Czech-CAC hold three
documents each. This control builds test windows of the training genres from the
training files (lid_data.control_parts):
  held   15 % of the training documents of CAC (drawn within each genre) and of
         SNK (drawn within each source text) are held out and removed from
         training; test windows are cut from the held-out documents (400 per
         language and seed).
  work   each of the four largest SNK sources (literary works) is held out in
         turn: the Slovak training windows come from the other sources and the
         Slovak test windows from the held-out work (400 per seed).
The windows of the other languages are the reference windows of the same seed,
so a control model differs from the reference model only in its Czech and Slovak
training windows. All ten models use the hyperparameters fixed on the reference
validation windows. For the HMM only the Czech and Slovak models are retrained
(same seeds and the vocabulary of the reference model; a character outside it
becomes the unknown symbol); the other four are the saved reference models. With
the reference windows this partial retraining reproduces the saved Czech model
(checked below for seed 0).
Every model is applied to the official test windows of the seed and to the
control windows. Writes results/results_runs_control.csv,
results/control_design.json and the predictions, with the block and the document
of each window, to <CS_WORKDIR>/.cache/paperC/preds_rev (setting "control").
Environment variable JOB: held, works or all (default all).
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
UD = os.path.join(W, ".cache", "data", "ud")
C_RES = os.path.join(os.path.dirname(CODE), "results")
PRED = os.path.join(W, ".cache", "paperC", "preds_rev")
HMMP = os.path.join(W, ".cache", "paperC", "hmm_params")
RUNS = os.path.join(C_RES, "results_runs_control.csv")
JOB = os.environ.get("JOB", "all")
SEEDS = [0, 1, 2]
MODELS = ["NC", "NB", "LR-uni", "MLP-uni", "LR-uni-tfidf", "MC1", "LR-12", "MC2", "LR-ngram"]
fixed = json.load(open(os.path.join(C_RES, "selected_hyperparameters_revision.json")))["fixed"]
EPS = json.load(open(os.path.join(C_RES, "hmm_eps_selected.json")))["eps"]
N_TR, N_TE = LD.N_PER_LANG["train"], LD.N_PER_LANG["test"]
blocks = LD.load_blocks(UD)
cp = LD.control_parts(UD)
json.dump({"hold_share": LD.CONTROL_HOLD,
           "held": {lang: {k: v for k, v in d.items() if k.startswith("n_")} | {"kept_blocks": len(d["kept"]), "held_blocks": len(d["held"]),
                                                                              "held_blocks_by_source": {s: d["held_sources"].count(s) for s in sorted(set(d["held_sources"]))}}
                    for lang, d in cp["held"].items()},
           "works": {w: {"sentences": d["n_sents"], "work_blocks": len(d["work"]), "rest_blocks": len(d["rest"]),
                         "work_documents": len(set(d["work_docs"]))} for w, d in cp["works"].items()}},
          open(os.path.join(C_RES, "control_design.json"), "w"), indent=1)
done = set()
if os.path.exists(RUNS):
    prev = pd.read_csv(RUNS)
    done = set(zip(prev.train_set, prev.test_set, prev.seed, prev.model))


FIELDS = (["setting", "train_set", "test_set", "seed", "model", "accuracy", "n", "seconds"]
          + [f"recall_{lang}" for lang in LD.LANGS] + ["em_iters", "unknown_train_chars", "note"])


def write_row(row):
    """Append one row with a fixed set of columns (rows have different fields)."""
    pd.DataFrame([row]).reindex(columns=FIELDS).to_csv(RUNS, mode="a", header=not os.path.exists(RUNS), index=False)


def record(train_set, test_set, seed, model, test, pred, secs, extra=None):
    y, pred = np.array(test["labels"]), np.asarray(pred)
    row = {"setting": "control", "train_set": train_set, "test_set": test_set, "seed": seed, "model": model,
           "accuracy": float(np.mean(pred == y)), "n": len(y), "seconds": secs}
    for lang in [l for l in LD.LANGS if l in set(y)]:
        row[f"recall_{lang}"] = float(np.mean(pred[y == lang] == lang))
    if extra:
        row.update(extra)
    write_row(row)
    np.savez_compressed(os.path.join(PRED, f"control__{train_set}__{test_set}__s{seed}__{model}.npz"), y=y, pred=pred,
                        blocks=np.asarray(test["blocks"]), docs=np.asarray([str(d) for d in test["docs"]]))


def training_set(ref_train, repl):
    """Reference training windows with the windows of the languages in `repl` replaced."""
    texts, labels = [], []
    for lang in LD.LANGS:
        own = repl.get(lang) or [t for t, l in zip(ref_train.texts, ref_train.labels) if l == lang]
        assert len(own) == N_TR
        texts += own
        labels += [lang] * N_TR
    return texts, labels


def hmm_partial(seed, texts, labels, retrain):
    """Reference HMM classifier of the seed with the models of the languages in `retrain` trained again."""
    path = os.path.join(HMMP, f"len50_S64_s{seed}.npz")
    itos = [str(c) for c in np.load(path)["itos"]]
    stoi = {c: i for i, c in enumerate(itos)}
    enc = lambda tt: np.array([[stoi.get(c, 0) for c in t] for t in tt], dtype=np.int64)  # noqa: E731
    clf = LM.HMMClassifier.load(path, eps=EPS)
    codes, y = enc(texts), np.asarray(labels)
    unk = {}
    for lang in retrain:
        i = clf.classes.index(lang)
        cc = codes[y == lang]
        unk[lang] = int(np.sum(cc == 0))
        pi, A, B, trace = LM.baum_welch(cc, clf.n_states, len(itos), seed=1000 * seed + i, n_iter=clf.n_iter, tol=clf.tol)
        clf.raw[i] = (pi, A, B)
        clf.iters[i] = len(trace)
    clf.set_eps(EPS)
    return clf, enc, unk


def run_all(train_set, seed, texts, labels, tests, retrain):
    """Fit the ten models on (texts, labels) and apply them to every test set in `tests`."""
    for model in MODELS:
        if all((train_set, ts, seed, model) in done for ts in tests):
            continue
        t1 = time.time()
        m = LM.Fitted(model, fixed.get(model, {}), seed, texts, labels)
        secs = time.time() - t1
        for ts, test in tests.items():
            record(train_set, ts, seed, model, test, m.predict(test["texts"]), secs)
    if not all((train_set, ts, seed, "HMM") in done for ts in tests):
        t1 = time.time()
        clf, enc, unk = hmm_partial(seed, texts, labels, retrain)
        secs = time.time() - t1
        for ts, test in tests.items():
            record(train_set, ts, seed, "HMM", test, clf.predict(enc(test["texts"])), secs,
                   extra={"em_iters": "|".join(map(str, clf.iters)), "unknown_train_chars": json.dumps(unk)})


t0 = time.time()
with threadpool_limits(1):
    for seed in SEEDS:
        ref = LE.get_sets(blocks, 50, "clean", seed)
        official = {"texts": ref["test"].texts, "labels": ref["test"].labels, "blocks": ref["test"].blocks,
                    "docs": [None] * len(ref["test"].texts)}
        if JOB in ("held", "all"):
            if seed == 0 and ("check", "check", 0, "HMM") not in done:
                # partial retraining on the reference windows must give the saved Czech model
                clf, _, _ = hmm_partial(0, ref["train"].texts, ref["train"].labels, ["cs"])
                saved = LM.HMMClassifier.load(os.path.join(HMMP, "len50_S64_s0.npz"), eps=EPS)
                i = clf.classes.index("cs")
                dmax = max(float(np.max(np.abs(a - b))) for a, b in zip(clf.raw[i], saved.raw[i]))
                assert dmax < 1e-12, dmax
                write_row({"setting": "control", "train_set": "check", "test_set": "check", "seed": 0, "model": "HMM",
                           "accuracy": np.nan, "n": 0, "seconds": time.time() - t0,
                           "note": f"partial retraining reproduces the saved Czech HMM, max abs difference {dmax:.1e}"})
                print("partial HMM retraining reproduces the saved Czech model, max abs difference", dmax, flush=True)
            repl, held = {}, {"texts": [], "labels": [], "blocks": [], "docs": []}
            for j, lang in enumerate(("cs", "sk")):
                d = cp["held"][lang]
                repl[lang], _ = LD.control_windows(d["kept"], N_TR, seed, 11 + j)
                tx, bl = LD.control_windows(d["held"], N_TE, seed, 21 + j)
                held["texts"] += tx
                held["labels"] += [lang] * N_TE
                held["blocks"] += bl
                held["docs"] += [d["held_docs"][b] for b in bl]
            texts, labels = training_set(ref["train"], repl)
            run_all("held", seed, texts, labels, {"official": official, "held": held}, ["cs", "sk"])
            print("held seed", seed, "done", round(time.time() - t0), "s", flush=True)
        if JOB in ("works", "all"):
            for j, w in enumerate(LD.SNK_WORKS):
                d = cp["works"][w]
                sk_train, _ = LD.control_windows(d["rest"], N_TR, seed, 31 + j)
                tx, bl = LD.control_windows(d["work"], N_TE, seed, 41 + j)
                work = {"texts": tx, "labels": ["sk"] * N_TE, "blocks": bl, "docs": [d["work_docs"][b] for b in bl]}
                texts, labels = training_set(ref["train"], {"sk": sk_train})
                run_all(f"work-{w}", seed, texts, labels, {"official": official, "work": work}, ["sk"])
                print("work", w, "seed", seed, "done", round(time.time() - t0), "s", flush=True)
print("JOB", JOB, "ALL DONE", round(time.time() - t0), "s")
