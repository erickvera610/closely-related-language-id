"""OpenLID-v3 reference for Paper C (run in an environment with fasttext).

The released OpenLID-v3 model (HPLT/OpenLID-v3, revision
6b9560483e17e42f48d86cebf22b4b58dffeaa70) is applied, without retraining, to
the same test windows as the other models (every condition and seed).
  * "closed6": the prediction is the most probable of the six study languages
  * "open":    the prediction is the model's top-1 label among all its labels;
               a label outside the six study languages counts as an error
Writes results/openlid_v3_runs.csv (or checks it against an existing file
when CHECK=1) and prints the number of labels of the model.
Revision (round 1): the per-window predictions are also saved (with the
block of each window, for the cluster bootstrap), the model is also applied to
the transliteration variant and to windows from other UD treebanks, and the
labels that receive the 'open' errors are tabulated
(results/openlid_v3_open_errors.csv).
"""
import glob
import os
import sys

import fasttext
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import lid_data as LD  # noqa: E402

# same seeds, conditions and windows as lid_experiments.py (not imported: it needs hmmlearn)
SEEDS = [0, 1, 2]
CONDITIONS = [("len20", 20, "clean"), ("len50", 50, "clean"), ("len100", 100, "clean"),
              ("nodiac50", 50, "nodiac"), ("shuffle50", 50, "shuffle")]


def get_sets(blocks, length, kind, seed):
    sets = LD.build_windows(blocks, length, LD.N_PER_LANG, seed=seed)
    return LD.transform(sets, kind, seed)


W = os.environ["CS_WORKDIR"]
UD = os.path.join(W, ".cache", "data", "ud")
C_RES = os.path.join(os.path.dirname(CODE), "results")
MODEL = glob.glob(os.path.join(W, ".cache", "hf", "models--HPLT--OpenLID-v3", "snapshots", "*", "openlid-v3.bin"))[0]
LABELS = {"es": "spa_Latn", "pt": "por_Latn", "cs": "ces_Latn", "sk": "slk_Latn", "da": "dan_Latn", "nb": "nob_Latn"}

model = fasttext.load_model(MODEL)
all_labels = [l.replace("__label__", "") for l in model.get_labels()]
print("OpenLID-v3 labels:", len(all_labels), "| study labels present:",
      {k: v in all_labels for k, v in LABELS.items()}, flush=True)
inv = {v: k for k, v in LABELS.items()}
sister = {a: b for p in LD.PAIRS for a, b in (p, p[::-1])}
blocks = LD.load_blocks(UD)
PRED = os.path.join(W, ".cache", "paperC", "preds_rev")
os.makedirs(PRED, exist_ok=True)
UDX = os.path.join(W, ".cache", "data", "ud_extra")
XSRC = {"pud": {"es": "es_pud", "pt": "pt_pud", "cs": "cs_pud"}, "gsd": {"es": "es_gsd", "pt": "pt_gsd"},
        "fictree": {"cs": "cs_fictree"}}


def predict(texts):
    labs, probs = model.predict(list(texts), k=-1)
    closed, opened, tops = [], [], []
    for ls, ps in zip(labs, probs):
        d = {l.replace("__label__", ""): p for l, p in zip(ls, ps)}
        closed.append(max(LABELS, key=lambda k: d.get(LABELS[k], 0.0)))
        top = ls[0].replace("__label__", "")
        tops.append(top)
        opened.append(inv.get(top, "other"))
    return np.array(closed), np.array(opened), np.array(tops)


def save(setting, test_set, seed, ws, closed, opened, tops):
    for name, pred in (("OL-closed", closed), ("OL-open", opened)):
        np.savez_compressed(os.path.join(PRED, f"{setting}__none__{test_set}__s{seed}__{name}.npz"),
                            y=np.array(ws.labels), pred=pred, blocks=np.asarray(ws.blocks), top=tops)


open_err = []
tblocks = LD.transform_blocks(blocks, "translit")
for seed in SEEDS:
    extra_sets = {"translit50": LD.build_windows(tblocks, 50, LD.N_PER_LANG, seed=seed)["test"]}
    for src, langs in XSRC.items():
        bl = LD.load_blocks_from({lang: os.path.join(UDX, tb, f"{tb}-ud-test.conllu") for lang, tb in langs.items()})
        extra_sets[src] = LD.sample_windows(bl, 50, 400, seed)
    for name, ws in extra_sets.items():
        c, o, t = predict(ws.texts)
        save("openlid", name, seed, ws, c, o, t)
rows = []
for seed in SEEDS:
    for cond, length, kind in CONDITIONS:
        sets = get_sets(blocks, length, kind, seed)
        texts, y = sets["test"].texts, np.array(sets["test"].labels)
        closed, opened, tops = predict(texts)
        save("openlid", cond, seed, sets["test"], closed, opened, tops)
        for t_lang, top in zip(y, tops):
            if inv.get(top) != t_lang:
                open_err.append({"condition": cond, "seed": seed, "true": t_lang, "predicted_label": top})
        closed, opened = list(closed), list(opened)
        for name, pred in (("OpenLID-v3 (closed6)", np.array(closed)), ("OpenLID-v3 (open)", np.array(opened))):
            err = pred != y
            row = {"condition": cond, "length": length, "kind": kind, "seed": seed, "model": name,
                   "accuracy": float(np.mean(pred == y)), "n_errors": int(err.sum()),
                   "within_pair_errors": int(sum(1 for t, p in zip(y[err], pred[err]) if sister[t] == p)),
                   "outside_six": int(np.sum(pred == "other"))}
            f1s = f1_score(y, pred, labels=LD.LANGS, average=None)
            for lang, f in zip(LD.LANGS, f1s):
                row[f"f1_{lang}"] = f
            rows.append(row)
        print(cond, seed, round(rows[-2]["accuracy"], 4), round(rows[-1]["accuracy"], 4), flush=True)
oe = pd.DataFrame(open_err)
oe.groupby(["condition", "true", "predicted_label"]).size().rename("n").reset_index().to_csv(
    os.path.join(C_RES, "openlid_v3_open_errors.csv"), index=False)
new = pd.DataFrame(rows)
out = os.path.join(C_RES, "openlid_v3_runs.csv")
if os.environ.get("CHECK") == "1" and os.path.exists(out):
    old = pd.read_csv(out)
    m = old.merge(new, on=["condition", "seed", "model"], suffixes=("_old", "_new"))
    print("rows compared:", len(m), "| max |accuracy difference|:",
          float((m.accuracy_old - m.accuracy_new).abs().max()))
else:
    new.to_csv(out, index=False)
