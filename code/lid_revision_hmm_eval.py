"""Evaluate the HMMs saved by lid_revision_hmm.py (first revision of Paper C).

1. Emission smoothing as a hyperparameter: the 64-state models of the reference
   setting (seed 0) are scored on the clean 50-character validation windows with
   the floor eps in {1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7}; the most accurate value
   (ties: the larger eps) is used for every HMM result with fixed hyperparameters.
   For the per-condition re-tuning, the floor is selected again on the validation
   windows of each condition (seed 0); the number of states stays at 64.
2. Main runs of the 64-state HMM with the selected eps in the five conditions,
   and with the original eps = 1e-3 to check that the retrained models reproduce
   the first-submission predictions.
3. The settings of lid_revision_eval.py for the HMM (length control, diacritic
   shift, other treebanks, mixture training, transliteration variant).
4. Sensitivity of the 1-, 32- and 64-state models to eps at 50 characters; the
   chain-initialised HMM; and the 64-state models after 400 and 600 EM iterations.
5. Second revision: the chain-initialised HMMs trained with exactly 200 EM
   iterations for every language (HMM-chaineq; in HMM-chain the per-language
   tolerance rule stopped the Danish model after three iterations), and the
   128-state HMM on clean 50-character windows (HMM-128).
Rows go to results/results_runs_revision.csv (model names HMM, HMM-1, HMM-32,
HMM-chain, HMM-chaineq, HMM-128) and results/hmm_eps.csv; predictions to
.cache/paperC/preds_rev.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

CODE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_C_DIR"], "code")
sys.path.insert(0, CODE)
import lid_data as LD  # noqa: E402
import lid_experiments as LE  # noqa: E402
import lid_models as LM  # noqa: E402

W = os.environ["CS_WORKDIR"]
UD = os.path.join(W, ".cache", "data", "ud")
UDX = os.path.join(W, ".cache", "data", "ud_extra")
HP = os.path.join(W, ".cache", "paperC", "hmm_params")
PRED = os.path.join(W, ".cache", "paperC", "preds_rev")
C_RES = os.path.join(os.path.dirname(CODE), "results")
RUNS = os.path.join(C_RES, "results_runs_revision.csv")
SEEDS = [0, 1, 2]
EPS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
blocks = LD.load_blocks(UD)
tblocks = LD.transform_blocks(blocks, "translit")
XSRC = {"pud": {"es": "es_pud", "pt": "pt_pud", "cs": "cs_pud"},
        "gsd": {"es": "es_gsd", "pt": "pt_gsd"},
        "fictree": {"cs": "cs_fictree"}}


def sets_for(cond, seed):
    if cond in ("len20", "len50", "len100", "nodiac50", "shuffle50"):
        _, length, kind = [c for c in LE.CONDITIONS if c[0] == cond][0]
        return LE.get_sets(blocks, length, kind, seed)
    if cond == "mix50":
        return LD.mix_nodiac(LE.get_sets(blocks, 50, "clean", seed), seed)
    if cond == "translit50":
        return LD.build_windows(tblocks, 50, LD.N_PER_LANG, seed=seed)
    raise ValueError(cond)


def load(tag, eps):
    path = os.path.join(HP, tag + ".npz")
    if not os.path.exists(path):
        return None, None
    m = LM.HMMClassifier.load(path, eps=eps)
    voc = LM.Vocab([])
    voc.itos = [str(c) for c in np.load(path)["itos"]]
    voc.stoi = {c: i for i, c in enumerate(voc.itos)}
    return m, voc


def acc(m, voc, ws):
    pred = m.predict(voc.encode(ws.texts))
    return pred, float(np.mean(pred == np.array(ws.labels)))


done = set()
if os.path.exists(RUNS):
    prev = pd.read_csv(RUNS)
    done = set(zip(prev.setting, prev.train_cond, prev.test_set, prev.seed, prev.model))


def record(setting, train_cond, test_set, seed, model, cfg, ws, pred, extra=None):
    if (setting, train_cond, test_set, seed, model) in done:
        return
    y = np.array(ws.labels)
    pred = np.asarray(pred)
    row = {"setting": setting, "train_cond": train_cond, "test_set": test_set, "seed": seed, "model": model,
           "config": json.dumps(cfg), "accuracy": float(np.mean(pred == y)), "n": len(y), "seconds": np.nan}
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
    done.add((setting, train_cond, test_set, seed, model))


eps_rows = []
with threadpool_limits(1):
    # ------------------------------------------------ 1. select eps on validation (seed 0, reference setting)
    S0 = sets_for("len50", 0)
    m, voc = load("len50_S64_s0", 1e-3)
    val = {}
    for e in EPS:
        m.set_eps(e)
        val[e] = acc(m, voc, S0["val"])[1]
        eps_rows.append({"model": "HMM-64", "seed": 0, "eps": e, "split": "val", "accuracy": val[e]})
    best_eps = max(EPS, key=lambda e: (round(val[e], 6), e))
    print("validation accuracy by eps", val, "-> selected", best_eps, flush=True)
    # per-condition re-tuning (R7): the floor is selected again on the validation windows of each
    # condition (seed 0, the model trained in that condition); the number of states stays at 64
    eps_cond = {}
    for cond in ["len20", "len50", "len100", "nodiac50", "shuffle50", "translit50"]:
        m, voc = load(f"{cond}_S64_s0", 1e-3)
        if m is None:
            continue
        vs = sets_for(cond, 0)["val"]
        vc = {}
        grid = list(EPS)
        for e in grid:
            m.set_eps(e)
            vc[e] = acc(m, voc, vs)[1]
            eps_rows.append({"model": "HMM-64", "seed": 0, "eps": e, "split": f"val@{cond}", "accuracy": vc[e]})
        # grid extension at the edges, as for the other models (at most four added values)
        for _ in range(4):
            best = max(vc, key=lambda e: (round(vc[e], 6), e))
            lo, hi = min(vc), max(vc)
            if best not in (lo, hi):
                break
            nb = sorted(vc)[1] if best == lo else sorted(vc)[-2]
            if vc[best] - vc[nb] <= 0.001:
                break
            e = best / 10 if best == lo else best * 10
            m.set_eps(e)
            vc[e] = acc(m, voc, vs)[1]
            eps_rows.append({"model": "HMM-64", "seed": 0, "eps": e, "split": f"val@{cond}", "accuracy": vc[e]})
        eps_cond[cond] = max(vc, key=lambda e: (round(vc[e], 6), e))
        print(cond, "validation accuracy by eps", vc, "-> selected", eps_cond[cond], flush=True)
    json.dump({"eps": best_eps, "val_acc": val, "eps_retuned": eps_cond},
              open(os.path.join(C_RES, "hmm_eps_selected.json"), "w"), indent=1)
    # ------------------------------------------------ 2.-4.
    for seed in SEEDS:
        S = {c: sets_for(c, seed) for c in ["len20", "len50", "len100", "nodiac50", "shuffle50", "translit50", "mix50"]}
        for cond in ["len20", "len50", "len100", "nodiac50", "shuffle50", "translit50"]:
            m, voc = load(f"{cond}_S64_s{seed}", best_eps)
            if m is None:
                print("missing", cond, seed, flush=True)
                continue
            record("main", cond, cond, seed, "HMM", {"n_states": 64, "eps": best_eps}, S[cond]["test"],
                   m.predict(voc.encode(S[cond]["test"].texts)))
            if cond != "translit50":
                m.set_eps(1e-3)
                p_old_eps = m.predict(voc.encode(S[cond]["test"].texts))
                record("main-eps1e-3", cond, cond, seed, "HMM", {"n_states": 64, "eps": 1e-3}, S[cond]["test"],
                       p_old_eps)
                old_file = os.path.join(W, ".cache", "paperC", "preds", f"pred_{cond}_s{seed}_HMM.npz")
                if os.path.exists(old_file):
                    agree = float(np.mean(np.load(old_file)["pred"] == p_old_eps))
                    eps_rows.append({"model": "HMM-64-reproduction", "seed": seed, "eps": 1e-3,
                                     "split": f"agreement@{cond}", "accuracy": agree})
                    print("reproduction", cond, seed, "share of identical predictions", round(agree, 4), flush=True)
            e_c = eps_cond.get(cond, best_eps)
            m.set_eps(e_c)
            # floor re-tuned on this condition; states fixed at 64
            record("retuned", cond, cond, seed, "HMM", {"n_states": 64, "eps": e_c}, S[cond]["test"],
                   m.predict(voc.encode(S[cond]["test"].texts)))
        # trained on clean 50-character windows
        m, voc = load(f"len50_S64_s{seed}", best_eps)
        if m is not None:
            for ts in ["len20", "len50", "len100"]:
                record("lenctrl", "len50", ts, seed, "HMM", {"n_states": 64, "eps": best_eps}, S[ts]["test"],
                       m.predict(voc.encode(S[ts]["test"].texts)))
            for ts in ["nodiac50", "translit50"]:
                record("shift", "len50", ts, seed, "HMM", {"n_states": 64, "eps": best_eps}, S[ts]["test"],
                       m.predict(voc.encode(S[ts]["test"].texts)))
            insrc = LD.WindowSet(*[list(x) for x in zip(*[(t, l, b) for t, l, b in zip(
                S["len50"]["test"].texts, S["len50"]["test"].labels, S["len50"]["test"].blocks) if l in ("es", "pt", "cs")])])
            record("xsource", "len50", "insrc", seed, "HMM", {"n_states": 64, "eps": best_eps}, insrc,
                   m.predict(voc.encode(insrc.texts)))
            for src, langs in XSRC.items():
                bl = LD.load_blocks_from({lang: os.path.join(UDX, tb, f"{tb}-ud-test.conllu") for lang, tb in langs.items()})
                ws = LD.sample_windows(bl, 50, 400, seed)
                record("xsource", "len50", src, seed, "HMM", {"n_states": 64, "eps": best_eps}, ws,
                       m.predict(voc.encode(ws.texts)))
        m, voc = load(f"mix50_S64_s{seed}", best_eps)
        if m is not None:
            for ts in ("len50", "nodiac50"):
                record("mix", "mix50", ts, seed, "HMM", {"n_states": 64, "eps": best_eps}, S[ts]["test"],
                       m.predict(voc.encode(S[ts]["test"].texts)))
        # sensitivity to eps: 1, 32 and 64 states; chain-initialised HMM
        tags = {"HMM-1": f"len50_S1_s{seed}", "HMM-32": f"len50_S32_s{seed}", "HMM": f"len50_S64_s{seed}"}
        chain = [f for f in os.listdir(HP) if f.startswith("chain50_") and f.endswith(f"_s{seed}.npz")]
        if chain:
            tags["HMM-chain"] = chain[0][:-4]
        chain_eq = [f for f in os.listdir(HP) if f.startswith("chaineq50_") and f.endswith(f"_s{seed}.npz")]
        if chain_eq:
            tags["HMM-chaineq"] = chain_eq[0][:-4]
        if os.path.exists(os.path.join(HP, f"len50_S128_s{seed}.npz")):
            tags["HMM-128"] = f"len50_S128_s{seed}"
        for name, tag in tags.items():
            m, voc = load(tag, best_eps)
            if m is None:
                continue
            for e in EPS:
                m.set_eps(e)
                for split in ("val", "test"):
                    eps_rows.append({"model": name, "seed": seed, "eps": e, "split": split,
                                     "accuracy": acc(m, voc, S["len50"][split])[1],
                                     "em_iters_max": max(m.iters), "em_iters": "|".join(map(str, m.iters))})
            m.set_eps(best_eps)
            if name != "HMM":
                record("main", "len50", "len50", seed, name, {"tag": tag, "eps": best_eps}, S["len50"]["test"],
                       m.predict(voc.encode(S["len50"]["test"].texts)))
        # without diacritics: 32 states and the chain-initialised HMM (one state per symbol)
        tags = {"HMM-32": f"nodiac50_S32_s{seed}", "HMM": f"nodiac50_S64_s{seed}"}
        chain = [f for f in os.listdir(HP) if f.startswith("chainnd50_") and f.endswith(f"_s{seed}.npz")]
        if chain:
            tags["HMM-chain"] = chain[0][:-4]
        chain_eq = [f for f in os.listdir(HP) if f.startswith("chaineqnd50_") and f.endswith(f"_s{seed}.npz")]
        if chain_eq:
            tags["HMM-chaineq"] = chain_eq[0][:-4]
        for name, tag in tags.items():
            m, voc = load(tag, best_eps)
            if m is None:
                continue
            for e in EPS:
                m.set_eps(e)
                for split in ("val", "test"):
                    eps_rows.append({"model": name + "@nodiac50", "seed": seed, "eps": e, "split": split,
                                     "accuracy": acc(m, voc, S["nodiac50"][split])[1],
                                     "em_iters_max": max(m.iters), "em_iters": "|".join(map(str, m.iters))})
            m.set_eps(best_eps)
            if name != "HMM":
                record("main", "nodiac50", "nodiac50", seed, name, {"tag": tag, "eps": best_eps},
                       S["nodiac50"]["test"], m.predict(voc.encode(S["nodiac50"]["test"].texts)))
        # the bigram chain MC1 (k = 1) written as an HMM with one state per symbol, before any EM
        for cond_, suffix in (("len50", ""), ("nodiac50", "@nodiac50")):
            tr = S[cond_]["train"]
            voc = LM.Vocab(tr.texts)
            v = len(voc)
            mc = LM.MarkovChainClassifier(1.0).fit(voc.encode(tr.texts), tr.labels, v, LD.LANGS)
            hm = LM.HMMClassifier(v, seed)
            hm.classes, hm.iters, hm.raw = list(LD.LANGS), [0] * len(LD.LANGS), []
            for lt, ls in zip(mc.logT, mc.logS):
                A, pi = np.exp(lt).reshape(v, v), np.exp(ls)
                B = (1 - 1e-6) * np.eye(v) + 1e-6 / v
                hm.raw.append((pi / pi.sum(), A / A.sum(axis=1, keepdims=True), B / B.sum(axis=1, keepdims=True)))
            for e in sorted({1e-3, best_eps}):
                hm.set_eps(e)
                for split in ("val", "test"):
                    eps_rows.append({"model": "HMM-chainstart" + suffix, "seed": seed, "eps": e, "split": split,
                                     "accuracy": acc(hm, voc, S[cond_][split])[1], "em_iters_max": 0})
        # convergence: EM continued to 400 and 600 iterations (lid_hmm_convergence.py)
        for it in (400, 600):
            m, voc = load(f"len50_S64_s{seed}_it{it}", best_eps)
            if m is None:
                continue
            for e in sorted({1e-3, best_eps}):
                m.set_eps(e)
                for split in ("val", "test"):
                    eps_rows.append({"model": f"HMM-it{it}", "seed": seed, "eps": e, "split": split,
                                     "accuracy": acc(m, voc, S["len50"][split])[1],
                                     "em_iters_max": max(m.iters)})
        print("seed", seed, "evaluated", flush=True)
pd.DataFrame(eps_rows).to_csv(os.path.join(C_RES, "hmm_eps.csv"), index=False)
print(pd.DataFrame(eps_rows).pivot_table(index=["model", "eps"], columns="split", values="accuracy").round(4))
