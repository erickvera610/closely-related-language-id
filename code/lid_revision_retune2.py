"""Second pass of the per-condition re-tuning of Paper C (first revision).

1. Correction. In the first pass, LR-uni and MLP-uni trained on 20- or 100-character
   windows had their test counts rescaled to 50 characters (the rescaling meant for
   the length control only). Their tuning and re-tuned runs at L = 20 and L = 100
   are redone with the counts rescaled to the training length (no rescaling).
2. Grid extension. Where the value selected on a condition's validation windows lies
   at the edge of the model's grid and beats its neighbour by more than 0.1 points,
   the grid is extended in that direction, one value at a time (half-decade steps
   for alpha and k, decades for C), until the best value is interior, the curve is
   flat (difference at most 0.1 points) or four values have been added. This is the
   rule that the first submission applied to the HMM. The MLP grid (architectures)
   is not extended.
3. Every re-tuned run whose configuration changed is run again (three seeds).
Updates results/tuning_revision.csv (extension rows have extended = 1),
results/selected_hyperparameters_revision.json and results/results_runs_revision.csv.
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
RUNS = os.path.join(C_RES, "results_runs_revision.csv")
TUNE = os.path.join(C_RES, "tuning_revision.csv")
SEL = os.path.join(C_RES, "selected_hyperparameters_revision.json")
SEEDS = [0, 1, 2]
CONDS = ["len20", "len50", "len100", "nodiac50", "shuffle50", "translit50"]
TUNABLE = ["NB", "LR-uni", "MLP-uni", "MC1", "MC2", "LR-uni-tfidf", "LR-12", "LR-ngram"]
PARAM = {"NB": "alpha", "MC1": "k", "MC2": "k", "LR-uni": "C", "LR-uni-tfidf": "C", "LR-12": "C", "LR-ngram": "C"}
blocks = LD.load_blocks(UD)
tblocks = LD.transform_blocks(blocks, "translit")


def sets_for(cond, seed):
    if cond == "translit50":
        return LD.build_windows(tblocks, 50, LD.N_PER_LANG, seed=seed)
    _, length, kind = [c for c in LE.CONDITIONS if c[0] == cond][0]
    return LE.get_sets(blocks, length, kind, seed)


def val_acc(name, cfg, sets):
    m = LM.Fitted(name, cfg, 0, sets["train"].texts, sets["train"].labels)
    return float(np.mean(np.asarray(m.predict(sets["val"].texts)) == np.array(sets["val"].labels)))


def step(name, v, up):
    if PARAM[name] == "C":
        return v * 10 if up else v / 10
    # half-decade steps: 0.01, 0.03, 0.1, 0.3, 1, 3, 10, ...
    lg = np.log10(v)
    frac = lg - np.floor(lg)
    if up:
        return float(f"{(3 * 10 ** np.floor(lg)) if frac < 0.2 else 10 ** (np.floor(lg) + 1):.6g}")
    return float(f"{(10 ** np.floor(lg)) if frac > 0.2 else 3 * 10 ** (np.floor(lg) - 1):.6g}")


tune = pd.read_csv(TUNE)
if "extended" not in tune.columns:
    tune["extended"] = 0
sel = json.load(open(SEL))
runs = pd.read_csv(RUNS)
t0 = time.time()
changed = []
with threadpool_limits(1):
    # 1. redo the tuning of LR-uni and MLP-uni at L = 20 and 100
    for cond in ("len20", "len100"):
        S = sets_for(cond, 0)
        drop = tune.condition.eq(cond) & tune.model.isin(["LR-uni", "MLP-uni"])
        new_rows = []
        for name in ("LR-uni", "MLP-uni"):
            for cfg in LM.GRIDS[name]:
                t1 = time.time()
                new_rows.append({"model": name, "config": json.dumps(cfg), "val_acc": val_acc(name, cfg, S),
                                 "seconds": time.time() - t1, "condition": cond, "extended": 0})
        tune = pd.concat([tune[~drop], pd.DataFrame(new_rows)], ignore_index=True)
        for name in ("LR-uni", "MLP-uni"):
            g = tune[tune.condition.eq(cond) & tune.model.eq(name)]
            best = json.loads(g.config.iloc[int(np.argmax(g.val_acc.values))])
            sel[f"retuned@{cond}"][name] = best
            changed.append((cond, name))  # the old runs used the wrong rescaling, so they are redone in any case
        print(cond, "LR-uni / MLP-uni re-tuned:", sel[f"retuned@{cond}"]["LR-uni"], sel[f"retuned@{cond}"]["MLP-uni"],
              round(time.time() - t0), "s", flush=True)
    # 2. grid extension at the edges
    for cond in CONDS:
        S = None
        for name in PARAM:
            g = tune[tune.condition.eq(cond) & tune.model.eq(name)].copy()
            g["v"] = [json.loads(c)[PARAM[name]] for c in g.config]
            for _ in range(4):
                g = g.sort_values("v").reset_index(drop=True)
                i = int(np.argmax(g.val_acc.values))  # ties: the first (smaller) value, as in the first pass
                if 0 < i < len(g) - 1:
                    break
                nb = 1 if i == 0 else len(g) - 2
                if 100 * (g.val_acc[i] - g.val_acc[nb]) <= 0.1:
                    break
                S = S or sets_for(cond, 0)
                v_new = step(name, g.v[i], up=(i == len(g) - 1))
                cfg = {PARAM[name]: v_new}
                t1 = time.time()
                row = {"model": name, "config": json.dumps(cfg), "val_acc": val_acc(name, cfg, S),
                       "seconds": time.time() - t1, "condition": cond, "extended": 1}
                tune = pd.concat([tune, pd.DataFrame([row])], ignore_index=True)
                g = pd.concat([g, pd.DataFrame([{**row, "v": v_new}])], ignore_index=True)
                print(cond, name, "extended to", cfg, round(100 * row["val_acc"], 2), flush=True)
            g = g.sort_values("v").reset_index(drop=True)
            best = {PARAM[name]: float(g.v[int(np.argmax(g.val_acc.values))])}
            if best != {PARAM[name]: float(sel[f"retuned@{cond}"][name][PARAM[name]])}:
                print(cond, name, "new selection", sel[f"retuned@{cond}"][name], "->", best, flush=True)
                sel[f"retuned@{cond}"][name] = best
                changed.append((cond, name))
    tune.to_csv(TUNE, index=False)
    json.dump(sel, open(SEL, "w"), indent=1)
    # 3. re-run the re-tuned runs whose configuration changed
    changed = sorted(set(changed))
    print("re-tuned runs to redo:", changed, flush=True)
    keep = ~runs.apply(lambda r: r.setting == "retuned" and (r.train_cond, r.model) in changed, axis=1)
    runs = runs[keep]
    runs.to_csv(RUNS, index=False)
    for cond, name in changed:
        for seed in SEEDS:
            f = os.path.join(PRED, f"retuned__{cond}__{cond}__s{seed}__{name}.npz")
            if os.path.exists(f):
                os.remove(f)
    new = []
    for seed in SEEDS:
        for cond in sorted({c for c, _ in changed}):
            S = sets_for(cond, seed)
            for c2, name in changed:
                if c2 != cond:
                    continue
                cfg = sel[f"retuned@{cond}"][name]
                t1 = time.time()
                m = LM.Fitted(name, cfg, seed, S["train"].texts, S["train"].labels)
                pred = np.asarray(m.predict(S["test"].texts))
                y = np.array(S["test"].labels)
                row = {"setting": "retuned", "train_cond": cond, "test_set": cond, "seed": seed, "model": name,
                       "config": json.dumps(cfg), "accuracy": float(np.mean(pred == y)), "n": len(y),
                       "seconds": time.time() - t1}
                for lang in LD.LANGS:
                    tp = np.sum((pred == lang) & (y == lang))
                    fp = np.sum((pred == lang) & (y != lang))
                    fn = np.sum((pred != lang) & (y == lang))
                    row[f"f1_{lang}"] = 2 * tp / max(2 * tp + fp + fn, 1)
                row["macro_f1"] = float(np.mean([row[f"f1_{l}"] for l in LD.LANGS]))
                new.append(row)
                pd.DataFrame([row]).to_csv(RUNS, mode="a", header=False, index=False)
                np.savez_compressed(os.path.join(PRED, f"retuned__{cond}__{cond}__s{seed}__{name}.npz"),
                                    y=y, pred=pred, blocks=np.asarray(S["test"].blocks))
        print("seed", seed, "re-tuned runs redone", round(time.time() - t0), "s", flush=True)
print(pd.DataFrame(new).groupby(["train_cond", "model"]).accuracy.mean().round(4))
print("ALL DONE", round(time.time() - t0), "s")
