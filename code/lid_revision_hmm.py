"""HMM runs added in the first revision of Paper C; every trained model is saved.

The HMMs of the first submission were trained without keeping their parameters,
so the emission smoothing could not be tuned and the models could not be applied
to other test windows. This script retrains them with the same seeds and settings
(the random initialisation is seeded per run, so the 64-state models are the
same as before) and saves the unsmoothed parameters of every per-language HMM.
All evaluations (smoothing chosen on validation data, length control, diacritic
shift, other treebanks) are then made from the saved models in lid_revision_eval.py.

Jobs (environment variable JOB):
  H1  64 states, retrained in the reference and stress conditions (len50, nodiac50,
      shuffle50; seeds 0-2), then the continuation of EM for the reference model
      of seed 0 to 400 and 600 iterations. The convergence check of the article
      covers the three seeds: lid_hmm_convergence.py continues the models of
      seeds 1 and 2 in the same way (it skips the models that exist) and writes
      the trace of the training log-likelihood.
  H2  64 states at 20 and 100 characters (seeds 0-2).
  H3  64 states trained on a clean/diacritic-free mixture (mix50) and on the
      transliteration variant (translit50); 32 and 1 states at 50 characters; and
      an HMM with one state per character initialised at the bigram chain (chain50).
  H4  without diacritics (nodiac50): 32 states, and an HMM with one state per
      character initialised at the bigram chain (chainnd50).
  H5  (second revision) the chain-initialised HMMs of H3 and H4 again, with the
      tolerance stop disabled, so that every language's model runs exactly 200 EM
      iterations (tags chaineq50_*, chaineqnd50_*). In H3 and H4 the per-language
      tolerance rule stopped the Danish model (and once the Bokmaal model) after
      three iterations, while the other models ran 200; those runs are kept in the
      log and in the result files (model HMM-chain) only as a record and are not
      used for any conclusion.
  H6  (second revision) 128 states on clean 50-character windows (seeds 0-2), to see
      whether validation accuracy still rises beyond the 64 states of the grid.
Models go to <CS_WORKDIR>/.cache/paperC/hmm_params; a log of training times to
results/hmm_revision_log.csv.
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

W = os.environ["CS_WORKDIR"]
UD = os.path.join(W, ".cache", "data", "ud")
OUT = os.path.join(W, ".cache", "paperC", "hmm_params")
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(os.path.dirname(CODE), "results", "hmm_revision_log.csv")
JOB = os.environ.get("JOB", "H1")
SEEDS = [0, 1, 2]
blocks = LD.load_blocks(UD)


def sets_for(cond, seed):
    if cond in ("len20", "len50", "len100", "nodiac50", "shuffle50"):
        _, length, kind = [c for c in LE.CONDITIONS if c[0] == cond][0]
        return LE.get_sets(blocks, length, kind, seed)
    if cond == "mix50":
        return LD.mix_nodiac(LE.get_sets(blocks, 50, "clean", seed), seed)
    if cond == "translit50":
        tb = LD.transform_blocks(blocks, "translit")
        return LD.build_windows(tb, 50, LD.N_PER_LANG, seed=seed)
    raise ValueError(cond)


def log(row):
    pd.DataFrame([row]).to_csv(LOG, mode="a", header=not os.path.exists(LOG), index=False)


def train(cond, n_states, seed, tag=None, inits_fn=None, tol=1e-6):
    tag = tag or f"{cond}_S{n_states}_s{seed}"
    path = os.path.join(OUT, tag + ".npz")
    if os.path.exists(path):
        print("exists", tag, flush=True)
        return path
    sets = sets_for(cond, seed)
    vocab = LM.Vocab(sets["train"].texts)
    codes = vocab.encode(sets["train"].texts)
    y = sets["train"].labels
    inits = inits_fn(codes, y, len(vocab)) if inits_fn else None
    t0, c0 = time.time(), time.process_time()
    clf = LM.HMMClassifier(n_states, seed, tol=tol).fit(codes, y, len(vocab), LD.LANGS, inits=inits)
    secs, cpu = time.time() - t0, time.process_time() - c0
    clf.save(path, itos=np.array(vocab.itos), cond=cond)
    log({"tag": tag, "cond": cond, "n_states": n_states, "seed": seed, "wall_seconds": secs, "cpu_seconds": cpu,
         "em_iters": "|".join(map(str, clf.iters)), "vocab_size": len(vocab)})
    print(tag, "done", round(secs), "s wall", round(cpu), "s cpu, iters", clf.iters, flush=True)
    return path


def chain_inits(codes, y, v, k=1.0):
    """Start every language's HMM at its bigram chain: state i emits character i."""
    mc = LM.MarkovChainClassifier(k).fit(codes, y, v, LD.LANGS)
    out = []
    for lt, ls in zip(mc.logT, mc.logS):
        A = np.exp(lt).reshape(v, v)
        pi = np.exp(ls)
        delta = 1e-6
        B = (1 - delta) * np.eye(v) + delta / v
        out.append((pi / pi.sum(), A / A.sum(axis=1, keepdims=True), B / B.sum(axis=1, keepdims=True)))
    return out


with threadpool_limits(1):
    if JOB == "H1":
        for cond in ("len50", "nodiac50", "shuffle50"):
            for seed in SEEDS:
                train(cond, 64, seed)
        # convergence: continue EM of the seed-0 reference models
        base = os.path.join(OUT, "len50_S64_s0.npz")
        sets = sets_for("len50", 0)
        vocab = LM.Vocab(sets["train"].texts)
        codes = vocab.encode(sets["train"].texts)
        clf = LM.HMMClassifier.load(base)
        for extra_iters in (400, 600):
            tag = f"len50_S64_s0_it{extra_iters}"
            path = os.path.join(OUT, tag + ".npz")
            if os.path.exists(path):
                clf = LM.HMMClassifier.load(path)
                continue
            t0, c0 = time.time(), time.process_time()
            clf.continue_em(codes, sets["train"].labels, len(vocab), 200)
            clf.save(path, itos=np.array(vocab.itos), cond="len50")
            log({"tag": tag, "cond": "len50", "n_states": 64, "seed": 0, "wall_seconds": time.time() - t0,
                 "cpu_seconds": time.process_time() - c0, "em_iters": "|".join(map(str, clf.iters)),
                 "vocab_size": len(vocab)})
            print(tag, "done, iters", clf.iters, flush=True)
    elif JOB == "H2":
        for cond in ("len20", "len100"):
            for seed in SEEDS:
                train(cond, 64, seed)
    elif JOB == "H4":
        # without diacritics the training alphabet is small (about 29 symbols with the unknown one), so
        # 32 states exceed it: random-start and chain-initialised HMMs separate capacity from optimisation
        for seed in SEEDS:
            train("nodiac50", 32, seed)
        for seed in SEEDS:
            sets = sets_for("nodiac50", seed)
            v = len(LM.Vocab(sets["train"].texts))
            train("nodiac50", v, seed, tag=f"chainnd50_S{v}_s{seed}", inits_fn=chain_inits)
    elif JOB == "H3":
        for seed in SEEDS:
            train("len50", 1, seed)
        for seed in SEEDS:
            train("mix50", 64, seed)
        for seed in SEEDS:
            train("translit50", 64, seed)
        for seed in SEEDS:
            train("len50", 32, seed)
        for seed in SEEDS:
            sets = sets_for("len50", seed)
            v = len(LM.Vocab(sets["train"].texts))
            train("len50", v, seed, tag=f"chain50_S{v}_s{seed}", inits_fn=chain_inits)
    elif JOB == "H5":
        for cond, prefix in (("nodiac50", "chaineqnd50"), ("len50", "chaineq50")):
            for seed in SEEDS:
                sets = sets_for(cond, seed)
                v = len(LM.Vocab(sets["train"].texts))
                train(cond, v, seed, tag=f"{prefix}_S{v}_s{seed}", inits_fn=chain_inits, tol=-np.inf)
    elif JOB == "H6":
        for seed in SEEDS:
            train("len50", 128, seed)
    print("JOB", JOB, "ALL DONE", flush=True)
