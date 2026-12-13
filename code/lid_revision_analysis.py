"""Inference and descriptive analyses of the first revision of Paper C.

1. Cluster bootstrap. Test windows are clustered in blocks of four sentences,
   and the three seeds draw their windows from the same blocks. Every contrast
   quoted in the article is therefore estimated by one analysis that pools the
   seeds: blocks are resampled with replacement within each language and source
   (20,000 replicates), the same resampled blocks are used for all seeds and both
   models, and the statistic is the mean over seeds of the accuracy difference.
   We report the 95 % percentile interval, a two-sided percentile-bootstrap
   p-value, 2 (b + 1) / (R + 1) with b the number of replicates on the other side
   of zero (so that a p-value is never zero: with R = 20,000 it is at least
   1e-4), Holm-adjusted p-values over the family of quoted contrasts, the 90 %
   interval for equivalence tests (TOST with a
   margin of 1 point: equivalent if the 90 % interval lies inside (-1, 1)), and two
   ceiling-insensitive scales: the relative error reduction 1 - err_a / err_b and
   the difference of log-odds of a correct prediction.
2. How much test text the seeds share.
3. Number of observed characters per condition and seed.
4. Jensen-Shannon divergence between the languages of each pair with a
   within-language baseline (two random halves of the same language's training
   windows), for every seed.
Second revision (round 2), all appended so that the earlier contrasts keep the
same bootstrap replicates and values:
5. Contrasts restricted to a language pair, and a bootstrap that resamples
   documents instead of blocks where the treebank files mark documents (AnCora,
   Bosque, SNK, FicTree and the control sets; a block belongs to the document of
   its first sentence). CAC marks documents too, but its test file holds only
   three, and DDT, the Bokmaal treebank, PUD (documents of two or three
   sentences) and GSD keep blocks as units.
6. Paradigm contrasts with re-tuned models, under the diacritic shift and in the
   length control; the HMM against the order-free models on shuffled windows; the
   chain-initialised HMM trained with the same number of EM iterations for every
   language; the 128-state HMM.
7. The change of the order gain on other treebanks on three scales (points,
   error reduction, log-odds), the error-rate ratio of every model, and the
   share of Czech windows assigned to Slovak.
8. The Czech/Slovak control (lid_revision2_control.py).
9. Recall per language and the direction of the within-pair confusions.
10. Share of the test characters of one seed that lie in a test window of
    another seed.
Later rounds, appended in the same way:
11. The other treebanks by language, the control at the level of the pair with
    its Holm families, one summary per test set, the control with documents as
    resampling units, and the Czech windows of FicTree by work (rounds 3 and 4).
12. The Monte-Carlo error of two results that lie at a threshold: the scheme of
    the article repeated with 30 further generators (round 5; LID_MC_G sets
    another number, 0 skips the step).
Writes results/bootstrap_contrasts.csv, results/seed_overlap.csv,
results/vocab_sizes.csv, results/pair_divergence_rev.csv,
results/xsource_scales.csv, results/xsource_error_ratio.csv,
results/recall_by_language.csv, results/control_summary.csv,
results/control_scales.csv, results/control_error_ratio.csv,
results/xsource_by_language.csv, results/xsource_by_language_errors.csv,
results/control_pair.csv, results/control_pair_gains.csv,
results/control_holm_families.csv, results/xsource_summary.csv,
results/control_pair_docs.csv, results/mc_error.csv,
results/fictree_by_work.csv, results/hmm_transition_spread.csv and
results/extra_macros_rev.json.
"""
import collections
import glob
import json
import os
import random
import sys

import numpy as np
import pandas as pd

CODE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_C_DIR"], "code")
sys.path.insert(0, CODE)
import lid_analysis as LA  # noqa: E402
import lid_data as LD  # noqa: E402
import lid_experiments as LE  # noqa: E402

W = os.environ["CS_WORKDIR"]
UD = os.path.join(W, ".cache", "data", "ud")
UDX = os.path.join(W, ".cache", "data", "ud_extra")
P_OLD = os.path.join(W, ".cache", "paperC", "preds")
P_REV = os.path.join(W, ".cache", "paperC", "preds_rev")
C_RES = os.path.join(os.path.dirname(CODE), "results")
SEEDS = [0, 1, 2]
R = int(os.environ.get("LID_BOOT_R", "20000"))  # 20,000 replicates in the article; a smaller value only for a quick test
MARGIN = 1.0  # equivalence margin, accuracy points
blocks = LD.load_blocks(UD)
COND = {c: (L, k) for c, L, k in LE.CONDITIONS}

# ---------------------------------------------------------------- predictions
pred = {}  # (setting, train_cond, test_set, seed, model) -> dict(y, pred, blocks, source)
for f in glob.glob(os.path.join(P_REV, "*.npz")):
    setting, train_cond, test_set, s, model = os.path.basename(f)[:-4].split("__")
    z = np.load(f)
    pred[(setting, train_cond, test_set, int(s[1:]), model)] = {"y": z["y"], "pred": z["pred"], "blocks": z["blocks"]}
    if "docs" in z.files:
        pred[(setting, train_cond, test_set, int(s[1:]), model)]["docs"] = z["docs"]
test_blocks = {}
for cond, (L, kind) in COND.items():
    for seed in SEEDS:
        test_blocks[(cond, seed)] = np.array(LE.get_sets(blocks, L, kind, seed)["test"].blocks)
for f in glob.glob(os.path.join(P_OLD, "*.npz")):
    cond, s, model = os.path.basename(f)[5:-4].split("_", 2)
    if model == "HMM":
        continue  # the revised HMM results (validation-selected smoothing) come from preds_rev
    z = np.load(f)
    seed = int(s[1:])
    if ("main", cond, cond, seed, model) in pred:
        continue  # superseded by a revision run (LR-ngram on shuffled windows, exact analyzer)
    b = test_blocks[(cond, seed)]
    assert len(b) == len(z["y"])
    pred[("main", cond, cond, seed, model)] = {"y": z["y"], "pred": z["pred"], "blocks": b}


# the in-source comparison windows restricted to the languages of each other source (GSD: es, pt; FicTree: cs)
for key in [k for k in pred if k[0] == "xsource" and k[2] == "insrc"]:
    for sub, langs in (("insrc-espt", ("es", "pt")), ("insrc-cs", ("cs",))):
        d0 = pred[key]
        mk = np.isin(d0["y"], langs)
        pred[(key[0], key[1], sub, key[3], key[4])] = {k: v[mk] for k, v in d0.items()}


def source_of(test_set):
    return {"pud": "pud", "gsd": "gsd", "fictree": "fictree"}.get(test_set, "ud")


def source_key(key):
    """Bootstrap stratum of a run: the block list that its test windows index."""
    if key[0] == "control" and key[2] == "held":
        return "ctrl-held"
    if key[0] == "control" and key[2] == "work":
        return "ctrl-" + key[1]
    return source_of(key[2])


# ---------------------------------------------------------------- block bootstrap
n_blocks = {("ud", lang): len(blocks[lang]["test"]) for lang in LD.LANGS}
XSRC = {"pud": {"es": "es_pud", "pt": "pt_pud", "cs": "cs_pud"}, "gsd": {"es": "es_gsd", "pt": "pt_gsd"},
        "fictree": {"cs": "cs_fictree"}}
for src, langs in XSRC.items():
    bl = LD.load_blocks_from({lang: os.path.join(UDX, tb, f"{tb}-ud-test.conllu") for lang, tb in langs.items()})
    for lang, b in bl.items():
        n_blocks[(src, lang)] = len(b)
cp = LD.control_parts(UD)
for lang in ("cs", "sk"):
    n_blocks[("ctrl-held", lang)] = len(cp["held"][lang]["held"])
for w_ in LD.SNK_WORKS:
    n_blocks[(f"ctrl-work-{w_}", "sk")] = len(cp["works"][w_]["work"])
rng = np.random.default_rng(20261212)
counts = {k: np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(R)]).astype(np.float32)
          for k, n in n_blocks.items()}
# document-level resampling (round 2): documents are resampled with replacement and every block takes the
# count of its document. Generated after all block-level counts, so those are unchanged.
block_doc = {}
for lang in ("es", "pt", "sk"):
    _, d_, _ = LD.make_blocks_meta(LD.read_sentences_meta(os.path.join(UD, lang, f"{LD.TREEBANKS[lang]}-ud-test.conllu")))
    block_doc[("ud", lang)] = d_
_, d_, _ = LD.make_blocks_meta(LD.read_sentences_meta(os.path.join(UDX, "cs_fictree", "cs_fictree-ud-test.conllu")))
block_doc[("fictree", "cs")] = d_
for lang in ("cs", "sk"):
    block_doc[("ctrl-held", lang)] = cp["held"][lang]["held_docs"]
for w_ in LD.SNK_WORKS:
    block_doc[(f"ctrl-work-{w_}", "sk")] = cp["works"][w_]["work_docs"]
counts_doc, n_docs = {}, {}
for k, d_ in block_doc.items():
    assert len(d_) == n_blocks[k], k
    ids = {x: i for i, x in enumerate(dict.fromkeys(d_))}
    ix = np.array([ids[x] for x in d_])
    nd = len(ids)
    n_docs[k] = nd
    cd = np.stack([np.bincount(rng.integers(0, nd, nd), minlength=nd) for _ in range(R)]).astype(np.float32)
    counts_doc[k] = cd[:, ix]
_acc_cache = {}


def boot_acc(key, langs=None, unit="block", target=None):
    """Accuracy of one run under every bootstrap replicate (vector of length R) and on the data.

    langs: restrict to the windows of these languages (default: all). unit: "block", or "doc" to resample
    documents where they are marked (other strata keep blocks). target: if given, the statistic is the
    share of the windows that are assigned to this language (used for the direction of confusions).
    """
    ck = (key, langs, unit, target)
    if ck in _acc_cache:
        return _acc_cache[ck]
    d = pred[key]
    src = source_key(key)
    hit = (d["pred"] == (d["y"] if target is None else target)).astype(np.float32)
    num = np.zeros(R, np.float32)
    den = np.zeros(R, np.float32)
    use = np.zeros(len(hit), bool)
    for lang in np.unique(d["y"]):
        if langs is not None and lang not in langs:
            continue
        m = d["y"] == lang
        use |= m
        cw = counts_doc[(src, lang)] if unit == "doc" and (src, lang) in counts_doc else counts[(src, lang)]
        w = cw[:, d["blocks"][m]]
        num += w @ hit[m]
        den += w.sum(axis=1)
    out = (num / den, float(hit[use].mean()))
    _acc_cache[ck] = out
    return out


def boot_p(bd):
    """Two-sided percentile-bootstrap p-value with the +1 correction (never zero)."""
    b = min(int(np.sum(bd <= 0)), int(np.sum(bd >= 0)))
    return min(1.0, 2 * (b + 1) / (len(bd) + 1))


def contrast(name, family, keys_a, keys_b, langs=None, unit="block"):
    """keys_a, keys_b: lists of run keys (one per seed). Statistic: mean over seeds of acc_a - acc_b."""
    if any(k not in pred for k in keys_a + keys_b):
        print("skipped (runs missing):", name)
        return None
    ba = np.mean([boot_acc(k, langs, unit)[0] for k in keys_a], axis=0)
    bb = np.mean([boot_acc(k, langs, unit)[0] for k in keys_b], axis=0)
    ea = np.mean([boot_acc(k, langs, unit)[1] for k in keys_a])
    eb = np.mean([boot_acc(k, langs, unit)[1] for k in keys_b])
    d, bd = 100 * (ea - eb), 100 * (ba - bb)
    p = boot_p(bd)
    rer = 100 * (1 - (1 - ea) / (1 - eb)) if eb < 1 else np.nan
    brer = 100 * (1 - (1 - ba) / np.maximum(1 - bb, 1e-6))
    lo = np.log(ea / (1 - ea)) - np.log(eb / (1 - eb))
    blo = np.log(ba / (1 - ba)) - np.log(bb / (1 - bb))
    return {"contrast": name, "family": family, "acc_a": 100 * ea, "acc_b": 100 * eb, "diff": d,
            "ci95_lo": np.percentile(bd, 2.5), "ci95_hi": np.percentile(bd, 97.5),
            "ci90_lo": np.percentile(bd, 5), "ci90_hi": np.percentile(bd, 95), "p_boot": p,
            "rer": rer, "rer_lo": np.percentile(brer, 2.5), "rer_hi": np.percentile(brer, 97.5),
            "logodds": lo, "logodds_lo": np.percentile(blo, 2.5), "logodds_hi": np.percentile(blo, 97.5),
            "equivalent": bool(np.percentile(bd, 5) > -MARGIN and np.percentile(bd, 95) < MARGIN)}


def did(name, family, a1, b1, a2, b2, langs1=None, langs2=None, unit="block"):
    """Difference between two contrasts on different test sets: (a1 - b1) - (a2 - b2), in points."""
    if any(k not in pred for k in a1 + b1 + a2 + b2):
        print("skipped (runs missing):", name)
        return None
    _l = {id(a1): langs1, id(b1): langs1, id(a2): langs2, id(b2): langs2}
    bm = lambda ks: np.mean([boot_acc(k, _l[id(ks)], unit)[0] for k in ks], axis=0)  # noqa: E731
    em = lambda ks: np.mean([boot_acc(k, _l[id(ks)], unit)[1] for k in ks])  # noqa: E731
    d = 100 * ((em(a1) - em(b1)) - (em(a2) - em(b2)))
    bd = 100 * ((bm(a1) - bm(b1)) - (bm(a2) - bm(b2)))
    p = boot_p(bd)
    return {"contrast": name, "family": family, "acc_a": np.nan, "acc_b": np.nan, "diff": d,
            "ci95_lo": np.percentile(bd, 2.5), "ci95_hi": np.percentile(bd, 97.5),
            "ci90_lo": np.percentile(bd, 5), "ci90_hi": np.percentile(bd, 95), "p_boot": p,
            "rer": np.nan, "rer_lo": np.nan, "rer_hi": np.nan, "logodds": np.nan, "logodds_lo": np.nan,
            "logodds_hi": np.nan, "equivalent": bool(np.percentile(bd, 5) > -MARGIN and np.percentile(bd, 95) < MARGIN)}


def K(setting, cond, model, test=None, train=None):
    return [(setting, train or cond, test or cond, s, model) for s in SEEDS]


rows = []
CONDS = ["len20", "len50", "len100", "nodiac50", "shuffle50"]
for c in CONDS:
    # order, discriminative, feature-matched (same vectorizer) and original contrast
    rows.append(contrast(f"order_disc_matched@{c}", "order", K("main", c, "LR-ngram"), K("main", c, "LR-uni-tfidf")))
    rows.append(contrast(f"order_disc_bigram@{c}", "order", K("main", c, "LR-12"), K("main", c, "LR-uni-tfidf")))
    rows.append(contrast(f"order_disc_orig@{c}", "orig", K("main", c, "LR-ngram"), K("main", c, "LR-uni")))
    rows.append(contrast(f"order_gen_bigram@{c}", "order", K("main", c, "MC1"), K("main", c, "NB")))
    rows.append(contrast(f"order_gen_trigram@{c}", "order", K("main", c, "MC2"), K("main", c, "NB")))
    # paradigm at matched order
    rows.append(contrast(f"paradigm_uni@{c}", "paradigm", K("main", c, "LR-uni-tfidf"), K("main", c, "NB")))
    rows.append(contrast(f"paradigm_bi@{c}", "paradigm", K("main", c, "LR-12"), K("main", c, "MC1")))
    rows.append(contrast(f"paradigm_tri@{c}", "paradigm", K("main", c, "LR-ngram"), K("main", c, "MC2")))
    # HMM against the visible chain
    rows.append(contrast(f"hmm_mc1@{c}", "hmm", K("main", c, "HMM"), K("main", c, "MC1")))
    # re-tuned order contrasts
    rows.append(contrast(f"order_disc_matched_retuned@{c}", "retuned", K("retuned", c, "LR-ngram"),
                         K("retuned", c, "LR-uni-tfidf")))
    rows.append(contrast(f"order_gen_bigram_retuned@{c}", "retuned", K("retuned", c, "MC1"), K("retuned", c, "NB")))
    rows.append(contrast(f"hmm_mc1_retuned@{c}", "retuned", K("retuned", c, "HMM"), K("retuned", c, "MC1")))
    # OpenLID-v3 (six labels) against the best retrained model
    rows.append(contrast(f"openlid_lrngram@{c}", "openlid", [("openlid", "none", c, s, "OL-closed") for s in SEEDS],
                         K("main", c, "LR-ngram")))
# HMM variants against the visible chain: 32 states on stripped windows (more states than observed characters),
# and the HMM with one state per symbol started at the chain, after EM
rows.append(contrast("hmm32_mc1@nodiac50", "hmm", K("main", "nodiac50", "HMM-32"), K("main", "nodiac50", "MC1")))
for c in ("len50", "nodiac50"):
    # round 2: HMM-chaineq (200 EM iterations for every language) replaces HMM-chain, in which the per-language
    # tolerance rule stopped the Danish model after three iterations; the old contrast is kept outside the family
    rows.append(contrast(f"hmmchaineq_mc1@{c}", "hmm", K("main", c, "HMM-chaineq"), K("main", c, "MC1")))
    rows.append(contrast(f"hmmchain_mc1@{c}", "superseded", K("main", c, "HMM-chain"), K("main", c, "MC1")))
# shuffling: order-aware against order-free, fixed and re-tuned
for st in ("main", "retuned"):
    rows.append(contrast(f"shuffle_lrngram_lrunitfidf@{st}", "shuffle", K(st, "shuffle50", "LR-ngram"),
                         K(st, "shuffle50", "LR-uni-tfidf")))
    rows.append(contrast(f"shuffle_mc1_nb@{st}", "shuffle", K(st, "shuffle50", "MC1"), K(st, "shuffle50", "NB")))
# diacritics: loss of each model when retrained (len50 -> nodiac50) and when shifted (trained on clean)
MODELS = ["NB", "LR-uni", "LR-uni-tfidf", "MLP-uni", "MC1", "MC2", "HMM", "LR-12", "LR-ngram"]
for mo in MODELS:
    rows.append(contrast(f"diac_retrained@{mo}", "diacritics", K("main", "len50", mo), K("main", "nodiac50", mo)))
    rows.append(contrast(f"diac_shift@{mo}", "diacritics", K("lenctrl", "len50", mo, test="len50", train="len50"),
                         K("shift", "len50", mo, test="nodiac50", train="len50")))
    rows.append(contrast(f"diac_mix_on_clean@{mo}", "diacritics", K("mix", "mix50", mo, test="len50", train="mix50"),
                         K("lenctrl", "len50", mo, test="len50", train="len50")))
    rows.append(contrast(f"diac_mix_on_stripped@{mo}", "diacritics",
                         K("mix", "mix50", mo, test="nodiac50", train="mix50"),
                         K("shift", "len50", mo, test="nodiac50", train="len50")))
    rows.append(contrast(f"diac_mix_vs_stripped@{mo}", "diacritics", K("main", "nodiac50", mo),
                         K("mix", "mix50", mo, test="nodiac50", train="mix50")))
    rows.append(contrast(f"shuffle_effect@{mo}", "diacritics", K("main", "shuffle50", mo), K("main", "len50", mo)))
    # length: test-length effect with training fixed at 50 characters, and the joint effect
    for L in ("len20", "len100"):
        rows.append(contrast(f"lenctrl_{L}@{mo}", "length", K("lenctrl", "len50", mo, test=L, train="len50"),
                             K("main", L, mo)))
for L in ("len20", "len50", "len100"):
    rows.append(contrast(f"order_disc_matched_lenctrl@{L}", "length",
                         K("lenctrl", "len50", "LR-ngram", test=L, train="len50"),
                         K("lenctrl", "len50", "LR-uni-tfidf", test=L, train="len50")))
    rows.append(contrast(f"order_gen_bigram_lenctrl@{L}", "length", K("lenctrl", "len50", "MC1", test=L, train="len50"),
                         K("lenctrl", "len50", "NB", test=L, train="len50")))
# other sources: order gains on PUD, GSD and FicTree windows against the in-source windows of the same languages
for src in ("insrc", "insrc-espt", "insrc-cs", "pud", "gsd", "fictree"):
    rows.append(contrast(f"xsrc_order_disc_matched@{src}", "source",
                         K("xsource", "len50", "LR-ngram", test=src, train="len50"),
                         K("xsource", "len50", "LR-uni-tfidf", test=src, train="len50")))
    rows.append(contrast(f"xsrc_order_gen_bigram@{src}", "source", K("xsource", "len50", "MC1", test=src, train="len50"),
                         K("xsource", "len50", "NB", test=src, train="len50")))
# does the order gain shrink on other treebanks? (gain on the other source minus gain on the same languages in-source)
for src, ins in (("pud", "insrc"), ("gsd", "insrc-espt"), ("fictree", "insrc-cs")):
    X = lambda mo, t: K("xsource", "len50", mo, test=t, train="len50")  # noqa: E731
    rows.append(did(f"xsrc_did_disc@{src}", "source-did", X("LR-ngram", src), X("LR-uni-tfidf", src),
                    X("LR-ngram", ins), X("LR-uni-tfidf", ins)))
    rows.append(did(f"xsrc_did_gen@{src}", "source-did", X("MC1", src), X("NB", src), X("MC1", ins), X("NB", ins)))
    rows.append(did(f"xsrc_did_orig@{src}", "orig", X("LR-ngram", src), X("LR-uni", src),
                    X("LR-ngram", ins), X("LR-uni", ins)))
# transliteration variant (retrained)
for mo in MODELS:
    rows.append(contrast(f"translit_retrained@{mo}", "translit", K("main", "len50", mo),
                         K("main", "translit50", mo)))
# ---------------------------------------------------------------- round 2: added contrasts (reported with intervals only)
# round 3: the nearest-centroid baseline in the diacritic conditions (the ranges quoted for the order-free models cover
# the learned models; the values of the baseline are stated once in the text)
rows.append(contrast("diac_retrained@NC", "baseline", K("main", "len50", "NC"), K("main", "nodiac50", "NC")))
rows.append(contrast("diac_shift@NC", "baseline", K("lenctrl", "len50", "NC", test="len50", train="len50"),
                     K("shift", "len50", "NC", test="nodiac50", train="len50")))
rows.append(contrast("diac_mix_on_clean@NC", "baseline", K("mix", "mix50", "NC", test="len50", train="mix50"),
                     K("lenctrl", "len50", "NC", test="len50", train="len50")))
rows.append(contrast("diac_mix_vs_stripped@NC", "baseline", K("main", "nodiac50", "NC"),
                     K("mix", "mix50", "NC", test="nodiac50", train="mix50")))
PAIRSETS = {"es-pt": ("es", "pt"), "cs-sk": ("cs", "sk"), "da-nb": ("da", "nb")}
PARA = (("uni", "LR-uni-tfidf", "NB"), ("bi", "LR-12", "MC1"), ("tri", "LR-ngram", "MC2"))
for c in CONDS + ["translit50"]:
    for nm, a, b in PARA:  # paradigm at matched order, every model re-tuned on the condition
        rows.append(contrast(f"paradigm_{nm}_retuned@{c}", "paradigm-retuned", K("retuned", c, a), K("retuned", c, b)))
for nm, a, b in PARA:
    rows.append(contrast(f"paradigm_{nm}@translit50", "paradigm-added", K("main", "translit50", a), K("main", "translit50", b)))
    for ts in ("nodiac50", "translit50"):  # models trained on clean windows, tested without diacritics
        rows.append(contrast(f"paradigm_{nm}_shift@{ts}", "paradigm-shift", K("shift", "len50", a, test=ts, train="len50"),
                             K("shift", "len50", b, test=ts, train="len50")))
    for L in ("len20", "len50", "len100"):  # models trained on 50-character windows
        rows.append(contrast(f"paradigm_{nm}_lenctrl@{L}", "paradigm-lenctrl", K("lenctrl", "len50", a, test=L, train="len50"),
                             K("lenctrl", "len50", b, test=L, train="len50")))
for L in ("len20", "len50", "len100"):
    rows.append(contrast(f"order_gen_trigram_lenctrl@{L}", "length", K("lenctrl", "len50", "MC2", test=L, train="len50"),
                         K("lenctrl", "len50", "NB", test=L, train="len50")))
    rows.append(contrast(f"order_disc_bigram_lenctrl@{L}", "length", K("lenctrl", "len50", "LR-12", test=L, train="len50"),
                         K("lenctrl", "len50", "LR-uni-tfidf", test=L, train="len50")))
# shuffled windows: the HMM and the trigram chain against the order-free models
for st in ("main", "retuned"):
    rows.append(contrast(f"shuffle_hmm_nb@{st}", "shuffle-added", K(st, "shuffle50", "HMM"), K(st, "shuffle50", "NB")))
    rows.append(contrast(f"shuffle_hmm_lrunitfidf@{st}", "shuffle-added", K(st, "shuffle50", "HMM"),
                         K(st, "shuffle50", "LR-uni-tfidf")))
    rows.append(contrast(f"shuffle_mc2_nb@{st}", "shuffle-added", K(st, "shuffle50", "MC2"), K(st, "shuffle50", "NB")))
    rows.append(contrast(f"shuffle_lr12_lrunitfidf@{st}", "shuffle-added", K(st, "shuffle50", "LR-12"),
                         K(st, "shuffle50", "LR-uni-tfidf")))
# HMM size: 32, 64 and 128 states against each other and against the chains (clean 50-character windows)
for nm, a, b in (("hmm128_hmm64", "HMM-128", "HMM"), ("hmm128_mc2", "HMM-128", "MC2"), ("hmm128_mc1", "HMM-128", "MC1"),
                 ("hmm64_mc2", "HMM", "MC2"), ("hmm32_mc1", "HMM-32", "MC1"), ("hmm64_hmm32", "HMM", "HMM-32"),
                 ("hmmchaineq_hmm64", "HMM-chaineq", "HMM"), ("hmmchaineq_mc2", "HMM-chaineq", "MC2")):
    rows.append(contrast(f"{nm}@len50", "hmm-added", K("main", "len50", a), K("main", "len50", b)))
for nm, a, b in (("hmm64_mc2", "HMM", "MC2"), ("hmm64_hmm32", "HMM", "HMM-32"), ("hmmchaineq_hmm64", "HMM-chaineq", "HMM"),
                 ("hmmchaineq_mc2", "HMM-chaineq", "MC2")):
    rows.append(contrast(f"{nm}@nodiac50", "hmm-added", K("main", "nodiac50", a), K("main", "nodiac50", b)))
for c_ in ("len50", "nodiac50"):
    rows.append(contrast(f"mc2_hmm64@{c_}", "hmm-added", K("main", c_, "MC2"), K("main", c_, "HMM")))
# contrasts by language pair, with blocks and with documents as resampling units
MAINC = (("order_disc_matched", "LR-ngram", "LR-uni-tfidf"), ("order_disc_bigram", "LR-12", "LR-uni-tfidf"),
         ("order_gen_bigram", "MC1", "NB"), ("order_gen_trigram", "MC2", "NB"), ("hmm_mc1", "HMM", "MC1"),
         ("paradigm_uni", "LR-uni-tfidf", "NB"), ("paradigm_bi", "LR-12", "MC1"), ("paradigm_tri", "LR-ngram", "MC2"))
for nm, a, b in MAINC:
    rows.append(contrast(f"docunit_{nm}@len50", "docunit", K("main", "len50", a), K("main", "len50", b), unit="doc"))
    for pn, pl in PAIRSETS.items():
        for unit in ("block", "doc"):
            rows.append(contrast(f"pair_{nm}@{pn}@{unit}", "pair", K("main", "len50", a), K("main", "len50", b),
                                 langs=pl, unit=unit))
_X = lambda mo, t: K("xsource", "len50", mo, test=t, train="len50")  # noqa: E731
rows.append(did("xsrc_did_disc@fictree@doc", "docunit", _X("LR-ngram", "fictree"), _X("LR-uni-tfidf", "fictree"),
                _X("LR-ngram", "insrc-cs"), _X("LR-uni-tfidf", "insrc-cs"), unit="doc"))
rows.append(did("xsrc_did_gen@fictree@doc", "docunit", _X("MC1", "fictree"), _X("NB", "fictree"),
                _X("MC1", "insrc-cs"), _X("NB", "insrc-cs"), unit="doc"))
# stripping against transliteration by pair: two window samples cut from the same blocks, so the same resampled
# blocks are applied to both
for mo in MODELS:
    for pn, pl in PAIRSETS.items():
        rows.append(contrast(f"translit_vs_stripped@{pn}@{mo}", "translit-pair", K("main", "translit50", mo),
                             K("main", "nodiac50", mo), langs=pl))
        rows.append(contrast(f"pair_stripped_effect@{pn}@{mo}", "translit-pair", K("main", "len50", mo),
                             K("main", "nodiac50", mo), langs=pl))
        rows.append(contrast(f"pair_translit_effect@{pn}@{mo}", "translit-pair", K("main", "len50", mo),
                             K("main", "translit50", mo), langs=pl))
# ---------------------------------------------------------------- round 2: Czech/Slovak control
WORKS = LD.SNK_WORKS


def KC(train, test, mo):
    return [("control", train, test, s, mo) for s in SEEDS]


def KW(test, mo):
    return [("control", f"work-{w}", test, s, mo) for w in WORKS for s in SEEDS]


GAINS = (("gen2", "MC1", "NB"), ("disc2", "LR-12", "LR-uni-tfidf"), ("gen3", "MC2", "NB"),
         ("disc3", "LR-ngram", "LR-uni-tfidf"), ("hmm", "HMM", "MC1"), ("para2", "LR-12", "MC1"), ("para3", "LR-ngram", "MC2"),
         ("hmmnb", "HMM", "NB"))
for g, a, b in GAINS:
    for ln, ll in (("sk", ("sk",)), ("cs", ("cs",)), ("pair", ("cs", "sk"))):
        # official test windows: reference models, and the control models (15 % of the Czech and Slovak documents removed)
        rows.append(contrast(f"ctl_{g}@official-ref@{ln}", "control", K("main", "len50", a), K("main", "len50", b), langs=ll))
        rows.append(contrast(f"ctl_{g}@official@{ln}", "control", KC("held", "official", a), KC("held", "official", b), langs=ll))
        for unit in ("block", "doc"):  # held-out documents of the training sources
            rows.append(contrast(f"ctl_{g}@held@{ln}@{unit}", "control", KC("held", "held", a), KC("held", "held", b),
                                 langs=ll, unit=unit))
        # is the gain different on the held-out documents and on the official windows? (the same control models)
        rows.append(did(f"ctl_did_{g}@held-official@{ln}", "control", KC("held", "held", a), KC("held", "held", b),
                        KC("held", "official", a), KC("held", "official", b), langs1=ll, langs2=ll))
    for unit in ("block", "doc"):  # Slovak works held out in turn (four works x three seeds)
        rows.append(contrast(f"ctl_{g}@work@sk@{unit}", "control", KW("work", a), KW("work", b), langs=("sk",), unit=unit))
    rows.append(did(f"ctl_did_{g}@work-official@sk", "control", KW("work", a), KW("work", b), KW("official", a),
                    KW("official", b), langs1=("sk",), langs2=("sk",)))
bc = pd.DataFrame([r for r in rows if r is not None])
# Holm adjustment within the family of contrasts quoted in the text
quoted = bc.family.isin(["order", "paradigm", "hmm", "openlid", "shuffle", "source-did"])
m = quoted.sum()
order = bc[quoted].p_boot.sort_values().index
adj, running = {}, 0.0
for i, ix in enumerate(order):
    running = max(running, min(1.0, (m - i) * bc.loc[ix, "p_boot"]))
    adj[ix] = running
bc["p_holm"] = bc.index.map(lambda ix: adj.get(ix, np.nan))
bc.to_csv(os.path.join(C_RES, "bootstrap_contrasts.csv"), index=False)

# ---------------------------------------------------------------- round 2: other treebanks on three scales
ex2 = {}
ALLM = ["NC", "NB", "LR-uni", "MLP-uni", "LR-uni-tfidf", "MC1", "LR-12", "MC2", "LR-ngram", "HMM"]


def _bm(ks, langs=None, unit="block", target=None):
    return np.mean([boot_acc(k, langs, unit, target)[0] for k in ks], axis=0)


def _em(ks, langs=None, unit="block", target=None):
    return float(np.mean([boot_acc(k, langs, unit, target)[1] for k in ks]))


def _clip(x):
    return np.clip(x, 1e-6, 1 - 1e-6)


SCALES = {"pts": lambda x, y: 100 * (x - y),
          "rer": lambda x, y: 100 * (1 - (1 - x) / np.maximum(1 - y, 1e-9)),
          "lor": lambda x, y: np.log(_clip(x) / (1 - _clip(x))) - np.log(_clip(y) / (1 - _clip(y)))}
sc_rows, er_rows = [], []
for src, ins in (("pud", "insrc"), ("gsd", "insrc-espt"), ("fictree", "insrc-cs")):
    for g, a, b in (("disc", "LR-ngram", "LR-uni-tfidf"), ("gen", "MC1", "NB"), ("gen3", "MC2", "NB"),
                    ("disc2", "LR-12", "LR-uni-tfidf")):
        if any(k not in pred for mo in (a, b) for t in (src, ins) for k in _X(mo, t)):
            continue
        for sc, f in SCALES.items():
            g_in = float(f(_em(_X(a, ins)), _em(_X(b, ins))))
            g_out = float(f(_em(_X(a, src)), _em(_X(b, src))))
            bd = f(_bm(_X(a, src)), _bm(_X(b, src))) - f(_bm(_X(a, ins)), _bm(_X(b, ins)))
            sc_rows.append({"source": src, "contrast": g, "model_a": a, "model_b": b, "scale": sc, "gain_in_source": g_in,
                            "gain_other": g_out, "change": g_out - g_in, "ci95_lo": np.percentile(bd, 2.5),
                            "ci95_hi": np.percentile(bd, 97.5)})
    for mo in ALLM:
        ko = _X(mo, src)
        if any(k not in pred for k in ko + _X(mo, ins)):
            continue
        e_in, e_out = 1 - _em(_X(mo, ins)), 1 - _em(ko)
        br = (1 - _bm(ko)) / np.maximum(1 - _bm(_X(mo, ins)), 1e-9)
        er_rows.append({"source": src, "model": mo, "error_in_source": 100 * e_in, "error_other": 100 * e_out,
                        "ratio": e_out / e_in, "ci95_lo": np.percentile(br, 2.5), "ci95_hi": np.percentile(br, 97.5)})
    # share of the Czech windows that are assigned to Slovak, in-source and on the other treebank
    if src in ("pud", "fictree"):
        for mo in ALLM:
            ki, ko = _X(mo, "insrc-cs"), _X(mo, src)
            if any(k not in pred for k in ki + ko):
                continue
            s_in, s_out = _em(ki, ("cs",), "block", "sk"), _em(ko, ("cs",), "block", "sk")
            bdiff = 100 * (_bm(ko, ("cs",), "block", "sk") - _bm(ki, ("cs",), "block", "sk"))
            er_rows.append({"source": src + "-cs-to-sk", "model": mo, "error_in_source": 100 * s_in, "error_other": 100 * s_out,
                            "ratio": s_out / s_in if s_in > 0 else np.nan, "ci95_lo": np.percentile(bdiff, 2.5),
                            "ci95_hi": np.percentile(bdiff, 97.5)})
sc = pd.DataFrame(sc_rows)
sc.to_csv(os.path.join(C_RES, "xsource_scales.csv"), index=False)
xer = pd.DataFrame(er_rows)
xer.to_csv(os.path.join(C_RES, "xsource_error_ratio.csv"), index=False)

# ---------------------------------------------------------------- round 2: recall per language and confusion directions
rc_rows = []
SIS = {a: b for p_ in LD.PAIRS for a, b in (p_, p_[::-1])}
for cond in ["len20", "len50", "len100", "nodiac50", "translit50", "shuffle50"]:
    for mo in ALLM + ["HMM-32", "HMM-chain", "HMM-chaineq", "HMM-128", "HMM-1"]:
        ks = K("main", cond, mo)
        if any(k not in pred for k in ks):
            continue
        row = {"setting": "main", "condition": cond, "model": mo}
        for lang in LD.LANGS:
            row[f"recall_{lang}"] = 100 * float(np.mean([np.mean(pred[k]["pred"][pred[k]["y"] == lang] == lang) for k in ks]))
            # windows of this language assigned to its sister language, per seed
            row[f"to_sister_{lang}"] = float(np.mean([np.sum(pred[k]["pred"][pred[k]["y"] == lang] == SIS[lang]) for k in ks]))
        if mo in ("HMM-chain", "HMM-chaineq"):
            for i_, k in enumerate(ks):
                row[f"recall_da_s{i_}"] = 100 * float(np.mean(pred[k]["pred"][pred[k]["y"] == "da"] == "da"))
        rc_rows.append(row)
rc = pd.DataFrame(rc_rows)
rc.to_csv(os.path.join(C_RES, "recall_by_language.csv"), index=False)

# ---------------------------------------------------------------- round 2: levels of the Czech/Slovak control
ct_rows = []


def level(test_name, keys, lang, unit="block"):
    if any(k not in pred for k in keys):
        return None
    b = 100 * _bm(keys, (lang,), unit)
    return {"test_set": test_name, "language": lang, "unit": unit, "recall": 100 * _em(keys, (lang,), unit),
            "ci95_lo": np.percentile(b, 2.5), "ci95_hi": np.percentile(b, 97.5), "runs": len(keys)}


for mo in ALLM:
    for lang in ("cs", "sk"):
        for nm, keys, unit in (("official, reference models", K("main", "len50", mo), "block"),
                               ("official, control models", KC("held", "official", mo), "block"),
                               ("held-out documents", KC("held", "held", mo), "block"),
                               ("held-out documents", KC("held", "held", mo), "doc")):
            r_ = level(nm, keys, lang, unit)
            if r_:
                ct_rows.append({"model": mo, **r_})
    for unit in ("block", "doc"):
        r_ = level("held-out works", KW("work", mo), "sk", unit)
        if r_:
            ct_rows.append({"model": mo, **r_})
    r_ = level("official, work-control models", KW("official", mo), "sk")
    if r_:
        ct_rows.append({"model": mo, **r_})
    for w_ in WORKS:  # each work separately
        r_ = level(f"work {w_}", [("control", f"work-{w_}", "work", s_, mo) for s_ in SEEDS], "sk")
        if r_:
            ct_rows.append({"model": mo, **r_})
ct = pd.DataFrame(ct_rows)
ct.to_csv(os.path.join(C_RES, "control_summary.csv"), index=False)

# the gains from order (and the HMM against the chain) in the control on three scales: recall of one language on
# the control windows against the official test windows, for the same control models
cs_rows = []
for g, a, b in GAINS:
    for lang in ("sk", "cs"):
        sets = [("held", KC("held", "held", a), KC("held", "held", b), KC("held", "official", a), KC("held", "official", b))]
        if lang == "sk":
            sets.append(("work", KW("work", a), KW("work", b), KW("official", a), KW("official", b)))
        for nm_, a1, b1, a0, b0 in sets:
            if any(k not in pred for k in a1 + b1 + a0 + b0):
                continue
            for sc_, f in SCALES.items():
                g_off = float(f(_em(a0, (lang,)), _em(b0, (lang,))))
                g_ctl = float(f(_em(a1, (lang,)), _em(b1, (lang,))))
                bd = f(_bm(a1, (lang,)), _bm(b1, (lang,))) - f(_bm(a0, (lang,)), _bm(b0, (lang,)))
                bo = f(_bm(a0, (lang,)), _bm(b0, (lang,)))
                bh = f(_bm(a1, (lang,)), _bm(b1, (lang,)))
                cs_rows.append({"test_set": nm_, "language": lang, "contrast": g, "model_a": a, "model_b": b, "scale": sc_,
                                "gain_official": g_off, "off_lo": np.percentile(bo, 2.5), "off_hi": np.percentile(bo, 97.5),
                                "gain_control": g_ctl, "ctl_lo": np.percentile(bh, 2.5), "ctl_hi": np.percentile(bh, 97.5),
                                "change": g_ctl - g_off, "ci95_lo": np.percentile(bd, 2.5), "ci95_hi": np.percentile(bd, 97.5),
                                "p_boot": boot_p(bd)})
csc = pd.DataFrame(cs_rows)
csc.to_csv(os.path.join(C_RES, "control_scales.csv"), index=False)

# error rate on the official test windows relative to the control windows, for the same control models
ce_rows = []
for mo in ALLM:
    for lang in ("sk", "cs"):
        sets = [("held", KC("held", "held", mo), KC("held", "official", mo))]
        if lang == "sk":
            sets.append(("work", KW("work", mo), KW("official", mo)))
        for nm_, kc, ko in sets:
            if any(k not in pred for k in kc + ko):
                continue
            e_ctl, e_off = 1 - _em(kc, (lang,)), 1 - _em(ko, (lang,))
            br = (1 - _bm(ko, (lang,))) / np.maximum(1 - _bm(kc, (lang,)), 1e-9)
            ce_rows.append({"test_set": nm_, "language": lang, "model": mo, "error_control": 100 * e_ctl,
                            "error_official": 100 * e_off, "ratio": e_off / e_ctl if e_ctl > 0 else np.nan,
                            "ci95_lo": np.percentile(br, 2.5), "ci95_hi": np.percentile(br, 97.5)})
cer = pd.DataFrame(ce_rows)
cer.to_csv(os.path.join(C_RES, "control_error_ratio.csv"), index=False)

# ---------------------------------------------------------------- round 3: other treebanks by language
def holm_adjust(p):
    """Holm-adjusted p-values, in the order of the input."""
    p = np.asarray(p, dtype=float)
    out, running = np.empty(len(p)), 0.0
    for i_, ix_ in enumerate(np.argsort(p, kind="stable")):
        running = max(running, min(1.0, (len(p) - i_) * p[ix_]))
        out[ix_] = running
    return out


# The windows of PUD and GSD are analysed by language against the in-source test windows of the same language(s), so
# that Czech text from other sources (PUD: news and Wikipedia; FicTree: fiction) is not pooled with Spanish and
# Portuguese. Every figure for a single language is the recall of that language. FicTree marks its documents (eight
# works), so its changes are also given with documents as resampling units (the in-source side keeps blocks). PUD and
# GSD both contain Spanish and Portuguese, so for each of them the two languages are also analysed together: that
# figure is an accuracy over the pair and does not depend on where a model draws the line between the two languages.
XSUB = [("pud-cs", "pud", ("cs",)), ("fictree-cs", "fictree", ("cs",)), ("pud-espt", "pud", ("es", "pt")),
        ("gsd-espt", "gsd", ("es", "pt")), ("gsd-es", "gsd", ("es",)), ("gsd-pt", "gsd", ("pt",))]
XGAINS = (("gen", "MC1", "NB"), ("gen3", "MC2", "NB"), ("hmm", "HMM", "NB"), ("disc2", "LR-12", "LR-uni-tfidf"),
          ("disc", "LR-ngram", "LR-uni-tfidf"))
xl_rows, xle_rows = [], []
for sub, src, langs in XSUB:
    for unit in ["block"] + (["doc"] if all((src, l_) in counts_doc for l_ in langs) else []):
        for g, a, b in XGAINS:
            ao, bo_, ai, bi_ = _X(a, src), _X(b, src), _X(a, "insrc"), _X(b, "insrc")
            if any(k not in pred for k in ao + bo_ + ai + bi_):
                continue
            for sc_, f in SCALES.items():
                g_in = float(f(_em(ai, langs), _em(bi_, langs)))
                g_out = float(f(_em(ao, langs), _em(bo_, langs)))
                bd = f(_bm(ao, langs, unit), _bm(bo_, langs, unit)) - f(_bm(ai, langs, unit), _bm(bi_, langs, unit))
                xl_rows.append({"subset": sub, "unit": unit, "contrast": g, "model_a": a, "model_b": b, "scale": sc_,
                                "gain_in_source": g_in, "gain_other": g_out, "change": g_out - g_in,
                                "ci95_lo": np.percentile(bd, 2.5), "ci95_hi": np.percentile(bd, 97.5), "p_boot": boot_p(bd)})
        for mo in ALLM:
            ko, ki = _X(mo, src), _X(mo, "insrc")
            if any(k not in pred for k in ko + ki):
                continue
            e_in, e_out = 1 - _em(ki, langs), 1 - _em(ko, langs)
            br = (1 - _bm(ko, langs, unit)) / np.maximum(1 - _bm(ki, langs, unit), 1e-9)
            xle_rows.append({"subset": sub, "unit": unit, "model": mo, "quantity": "error factor", "in_source": 100 * e_in,
                             "other": 100 * e_out, "value": e_out / e_in if e_in > 0 else np.nan,
                             "ci95_lo": np.percentile(br, 2.5), "ci95_hi": np.percentile(br, 97.5), "p_boot": boot_p(br - 1)})
            if langs == ("cs",):  # Czech windows assigned to Slovak: shares (%) and their change in points
                s_in, s_out = _em(ki, langs, "block", "sk"), _em(ko, langs, "block", "sk")
                bdf = 100 * (_bm(ko, langs, unit, "sk") - _bm(ki, langs, unit, "sk"))
                xle_rows.append({"subset": sub, "unit": unit, "model": mo, "quantity": "cs-to-sk", "in_source": 100 * s_in,
                                 "other": 100 * s_out, "value": 100 * (s_out - s_in), "ci95_lo": np.percentile(bdf, 2.5),
                                 "ci95_hi": np.percentile(bdf, 97.5), "p_boot": boot_p(bdf)})
xl = pd.DataFrame(xl_rows)
# Holm adjustment within the table of the article: the changes of the log-odds gains with blocks as units
xl["p_holm_table"] = np.nan
_m = (xl.unit == "block") & (xl.scale == "lor")
xl.loc[_m, "p_holm_table"] = holm_adjust(xl.loc[_m, "p_boot"].to_numpy())
xl.to_csv(os.path.join(C_RES, "xsource_by_language.csv"), index=False)
xle = pd.DataFrame(xle_rows)
xle.to_csv(os.path.join(C_RES, "xsource_by_language_errors.csv"), index=False)

# ---------------------------------------------------------------- round 3: the Czech/Slovak control at the level of the pair
# The recall of one language depends on where a model draws the line between Czech and Slovak. The control has both
# languages in both test sets, so the accuracy over the pair (the mean of the two recalls) is available.
def _pair_b(keys, unit="block"):
    return 0.5 * (_bm(keys, ("cs",), unit) + _bm(keys, ("sk",), unit))


def _pair_e(keys):
    return 0.5 * (_em(keys, ("cs",)) + _em(keys, ("sk",)))


cp_rows, cpg_rows = [], []
for mo in ALLM:
    sets = {"offref": K("main", "len50", mo), "offctl": KC("held", "official", mo), "held": KC("held", "held", mo)}
    if any(k not in pred for ks in sets.values() for k in ks):
        continue
    for nm_, ks in sets.items():
        b_ = 100 * _pair_b(ks)
        cp_rows.append({"model": mo, "quantity": "pair accuracy", "test_set": nm_, "value": 100 * _pair_e(ks),
                        "ci95_lo": np.percentile(b_, 2.5), "ci95_hi": np.percentile(b_, 97.5), "p_boot": np.nan})
    br = (1 - _pair_b(sets["offctl"])) / np.maximum(1 - _pair_b(sets["held"]), 1e-9)
    cp_rows.append({"model": mo, "quantity": "error factor", "test_set": "official/held",
                    "value": (1 - _pair_e(sets["offctl"])) / (1 - _pair_e(sets["held"])),
                    "ci95_lo": np.percentile(br, 2.5), "ci95_hi": np.percentile(br, 97.5), "p_boot": boot_p(br - 1)})
for g, a, b in GAINS:
    a0, b0, a1, b1 = KC("held", "official", a), KC("held", "official", b), KC("held", "held", a), KC("held", "held", b)
    ar, brf = K("main", "len50", a), K("main", "len50", b)
    if any(k not in pred for k in a0 + b0 + a1 + b1 + ar + brf):
        continue
    for sc_, f in SCALES.items():
        bo, bh, bref = f(_pair_b(a0), _pair_b(b0)), f(_pair_b(a1), _pair_b(b1)), f(_pair_b(ar), _pair_b(brf))
        g_off, g_held = float(f(_pair_e(a0), _pair_e(b0))), float(f(_pair_e(a1), _pair_e(b1)))
        cpg_rows.append({"contrast": g, "model_a": a, "model_b": b, "scale": sc_,
                         "gain_official": g_off, "off_lo": np.percentile(bo, 2.5), "off_hi": np.percentile(bo, 97.5),
                         "gain_held": g_held, "held_lo": np.percentile(bh, 2.5), "held_hi": np.percentile(bh, 97.5),
                         "change": g_held - g_off, "ci95_lo": np.percentile(bh - bo, 2.5), "ci95_hi": np.percentile(bh - bo, 97.5),
                         "p_boot": boot_p(bh - bo), "gain_official_ref": float(f(_pair_e(ar), _pair_e(brf))),
                         "ref_lo": np.percentile(bref, 2.5), "ref_hi": np.percentile(bref, 97.5)})
cpl = pd.DataFrame(cp_rows)
cpl.to_csv(os.path.join(C_RES, "control_pair.csv"), index=False)
cpg = pd.DataFrame(cpg_rows)
# Holm adjustment of the changes of the four gains from order on the log-odds scale in two families: the four changes
# at the level of the pair (the level at which the control is read; column p_holm_family of control_pair_gains.csv),
# and the eight changes of the recall of the two languages (column p_holm_family of control_scales.csv). The same
# four pair-level changes adjusted within wider families of the same table are in control_holm_families.csv.
_ORD = ["gen2", "disc2", "gen3", "disc3"]
_PAR = ["para2", "para3"]
cpg["p_holm_family"] = np.nan
_m = cpg.contrast.isin(_ORD) & (cpg.scale == "lor")
cpg.loc[_m, "p_holm_family"] = holm_adjust(cpg.loc[_m, "p_boot"].to_numpy())
cpg.to_csv(os.path.join(C_RES, "control_pair_gains.csv"), index=False)
csc["p_holm_family"] = np.nan
_m = (csc.test_set == "held") & csc.contrast.isin(_ORD) & (csc.scale == "lor")
csc.loc[_m, "p_holm_family"] = holm_adjust(csc.loc[_m, "p_boot"].to_numpy())
csc.to_csv(os.path.join(C_RES, "control_scales.csv"), index=False)
# sensitivity of the count to the family (round 4): the table of the article has 18 log-odds changes, the four gains
# from order and the two paradigm differences for the pair, for Slovak and for Czech
_p4 = cpg[cpg.contrast.isin(_ORD) & (cpg.scale == "lor")]
_p2 = cpg[cpg.contrast.isin(_PAR) & (cpg.scale == "lor")]
_p8 = csc[(csc.test_set == "held") & csc.contrast.isin(_ORD) & (csc.scale == "lor")]
_p4l = csc[(csc.test_set == "held") & csc.contrast.isin(_PAR) & (csc.scale == "lor")]
assert (len(_p4), len(_p2), len(_p8), len(_p4l)) == (4, 2, 8, 4)
hf_rows = []
for fam, parts in (("pair4", [_p4]), ("pair6", [_p4, _p2]), ("order12", [_p4, _p8]), ("table18", [_p4, _p2, _p8, _p4l])):
    pv = np.concatenate([t_.p_boot.to_numpy() for t_ in parts])
    for (_, r_), a_ in zip(_p4.iterrows(), holm_adjust(pv)[:len(_p4)]):
        hf_rows.append({"family": fam, "n_tests": len(pv), "contrast": r_.contrast, "model_a": r_.model_a, "model_b": r_.model_b,
                        "p_boot": r_.p_boot, "p_holm": a_})
chf = pd.DataFrame(hf_rows)
chf.to_csv(os.path.join(C_RES, "control_holm_families.csv"), index=False)

# ---------------------------------------------------------------- round 4: one summary per test set
# For every other test set, against the in-source test windows of the same language(s):
#  (i)   the mean of the changes of the five log-odds gains from order;
#  (ii)  the geometric mean of the error factors of the five order-aware models divided by that of the four learned
#        order-free models;
#  (iii) the share of the windows on which the unigram model of the same paradigm is right and the order-aware model
#        is wrong (order overrides a correct decision of the inventory), and the share on which both are wrong,
#        averaged over the five order-aware models. These two shares are in percentage points and need no relative scale.
# The Czech/Slovak control is summarised in the same way at the level of the pair, with the held-out documents of the
# training sources in the place of the in-source windows and the official windows in the place of the other test set.
AW5, FR4 = ["MC1", "LR-12", "MC2", "LR-ngram", "HMM"], ["NB", "LR-uni", "LR-uni-tfidf", "MLP-uni"]
CPAIRS5 = (("gen2", "MC1", "NB"), ("gen3", "MC2", "NB"), ("hmmnb", "HMM", "NB"), ("disc2", "LR-12", "LR-uni-tfidf"),
           ("disc3", "LR-ngram", "LR-uni-tfidf"))
_ind_cache = {}


def boot_ind(key_a, key_b, kind, langs=None, unit="block"):
    """Share of the windows (of the languages langs) on which run b is right and run a is wrong (kind "override") or
    both are wrong (kind "both"), under every bootstrap replicate and on the data. Both runs predict the same windows."""
    ck = (key_a, key_b, kind, langs, unit)
    if ck in _ind_cache:
        return _ind_cache[ck]
    da, db = pred[key_a], pred[key_b]
    assert np.array_equal(da["y"], db["y"]) and np.array_equal(da["blocks"], db["blocks"]), (key_a, key_b)
    src = source_key(key_a)
    wa, wb = da["pred"] != da["y"], db["pred"] != db["y"]
    hit = ((wa & ~wb) if kind == "override" else (wa & wb)).astype(np.float32)
    num_, den, use = np.zeros(R, np.float32), np.zeros(R, np.float32), np.zeros(len(hit), bool)
    for lang in np.unique(da["y"]):
        if langs is not None and lang not in langs:
            continue
        m_ = da["y"] == lang
        use |= m_
        cw = counts_doc[(src, lang)] if unit == "doc" and (src, lang) in counts_doc else counts[(src, lang)]
        w = cw[:, da["blocks"][m_]]
        num_ += w @ hit[m_]
        den += w.sum(axis=1)
    out = (num_ / den, float(hit[use].mean()))
    _ind_cache[ck] = out
    return out


def _ind_b(ka, kb, kind, langs=None, unit="block"):
    return np.mean([boot_ind(a_, b_, kind, langs, unit)[0] for a_, b_ in zip(ka, kb)], axis=0)


def _ind_e(ka, kb, kind, langs=None):
    return float(np.mean([boot_ind(a_, b_, kind, langs)[1] for a_, b_ in zip(ka, kb)]))


def _gm(xs):
    return np.exp(np.mean([np.log(np.maximum(x_, 1e-9)) for x_ in xs], axis=0))


def _ci(b_):
    return float(np.percentile(b_, 2.5)), float(np.percentile(b_, 97.5))


_LOR = SCALES["lor"]
xs_rows, _mean_boot = [], {}


def _summary_rows(name, unit, lor_b, lor_e, fa_b, fa_e, ff_b, ff_e, ind):
    """ind: kind -> (bootstrap in the reference text, estimate, bootstrap in the other text, estimate), in shares."""
    bmean, emean = np.mean(lor_b, axis=0), float(np.mean(lor_e))
    _mean_boot[(name, unit)] = (bmean, emean)
    lo, hi = _ci(bmean)
    xs_rows.append({"test_set": name, "unit": unit, "quantity": "mean log-odds change", "reference": np.nan, "other": np.nan,
                    "value": emean, "ci95_lo": lo, "ci95_hi": hi, "p_boot": boot_p(bmean)})
    br = _gm(fa_b) / _gm(ff_b)
    lo, hi = _ci(br)
    xs_rows.append({"test_set": name, "unit": unit, "quantity": "error-factor ratio", "reference": float(_gm(ff_e)), "other": float(_gm(fa_e)),
                    "value": float(_gm(fa_e) / _gm(ff_e)), "ci95_lo": lo, "ci95_hi": hi, "p_boot": boot_p(br - 1)})
    for kind, (bi, ei, bo, eo) in ind.items():
        lo, hi = _ci(100 * (bo - bi))
        xs_rows.append({"test_set": name, "unit": unit, "quantity": kind, "reference": 100 * ei, "other": 100 * eo,
                        "value": 100 * (eo - ei), "ci95_lo": lo, "ci95_hi": hi, "p_boot": boot_p(bo - bi)})


for sub, src, langs in XSUB:
    if any(k not in pred for mo in ALLM[1:] for t in (src, "insrc") for k in _X(mo, t)):
        continue
    for unit in ["block"] + (["doc"] if all((src, l_) in counts_doc for l_ in langs) else []):
        lor_b = [_LOR(_bm(_X(a, src), langs, unit), _bm(_X(b, src), langs, unit))
                 - _LOR(_bm(_X(a, "insrc"), langs, unit), _bm(_X(b, "insrc"), langs, unit)) for _, a, b in XGAINS]
        lor_e = [float(_LOR(_em(_X(a, src), langs), _em(_X(b, src), langs))) - float(_LOR(_em(_X(a, "insrc"), langs), _em(_X(b, "insrc"), langs)))
                 for _, a, b in XGAINS]
        fb = lambda mo: (1 - _bm(_X(mo, src), langs, unit)) / np.maximum(1 - _bm(_X(mo, "insrc"), langs, unit), 1e-9)  # noqa: E731
        fe = lambda mo: (1 - _em(_X(mo, src), langs)) / (1 - _em(_X(mo, "insrc"), langs))  # noqa: E731
        ind = {}
        for kind in ("override", "both"):
            ind[kind] = (np.mean([_ind_b(_X(a, "insrc"), _X(b, "insrc"), kind, langs, unit) for _, a, b in XGAINS], axis=0),
                         float(np.mean([_ind_e(_X(a, "insrc"), _X(b, "insrc"), kind, langs) for _, a, b in XGAINS])),
                         np.mean([_ind_b(_X(a, src), _X(b, src), kind, langs, unit) for _, a, b in XGAINS], axis=0),
                         float(np.mean([_ind_e(_X(a, src), _X(b, src), kind, langs) for _, a, b in XGAINS])))
        _summary_rows(sub, unit, lor_b, lor_e, [fb(m_) for m_ in AW5], [fe(m_) for m_ in AW5], [fb(m_) for m_ in FR4], [fe(m_) for m_ in FR4], ind)
# the control at the level of the pair: from the held-out documents of the training sources to the official windows
if all(k in pred for mo in ALLM[1:] for t in ("held", "official") for k in KC("held", t, mo)):
    for unit in ("block", "doc"):  # "doc": documents as resampling units on the held-out side
        pb_h = lambda mo: _pair_b(KC("held", "held", mo), unit)  # noqa: E731
        pb_o = lambda mo: _pair_b(KC("held", "official", mo))  # noqa: E731
        pe_h = lambda mo: _pair_e(KC("held", "held", mo))  # noqa: E731
        pe_o = lambda mo: _pair_e(KC("held", "official", mo))  # noqa: E731
        lor_b = [_LOR(pb_o(a), pb_o(b)) - _LOR(pb_h(a), pb_h(b)) for _, a, b in CPAIRS5]
        lor_e = [float(_LOR(pe_o(a), pe_o(b))) - float(_LOR(pe_h(a), pe_h(b))) for _, a, b in CPAIRS5]
        fb = lambda mo: (1 - pb_o(mo)) / np.maximum(1 - pb_h(mo), 1e-9)  # noqa: E731
        fe = lambda mo: (1 - pe_o(mo)) / (1 - pe_h(mo))  # noqa: E731
        ind = {}
        for kind in ("override", "both"):
            pi_b = lambda t, a, b, u: 0.5 * (_ind_b(KC("held", t, a), KC("held", t, b), kind, ("cs",), u) + _ind_b(KC("held", t, a), KC("held", t, b), kind, ("sk",), u))  # noqa: E731
            pi_e = lambda t, a, b: 0.5 * (_ind_e(KC("held", t, a), KC("held", t, b), kind, ("cs",)) + _ind_e(KC("held", t, a), KC("held", t, b), kind, ("sk",)))  # noqa: E731
            ind[kind] = (np.mean([pi_b("held", a, b, unit) for _, a, b in CPAIRS5], axis=0), float(np.mean([pi_e("held", a, b) for _, a, b in CPAIRS5])),
                         np.mean([pi_b("official", a, b, "block") for _, a, b in CPAIRS5], axis=0), float(np.mean([pi_e("official", a, b) for _, a, b in CPAIRS5])))
        _summary_rows("control-pair", unit, lor_b, lor_e, [fb(m_) for m_ in AW5], [fe(m_) for m_ in AW5], [fb(m_) for m_ in FR4], [fe(m_) for m_ in FR4], ind)
# is the mean change for Czech on PUD different from that for Spanish and Portuguese on PUD? (independent strata)
if ("pud-cs", "block") in _mean_boot and ("pud-espt", "block") in _mean_boot:
    bd_ = _mean_boot[("pud-cs", "block")][0] - _mean_boot[("pud-espt", "block")][0]
    lo, hi = _ci(bd_)
    xs_rows.append({"test_set": "pud-cs minus pud-espt", "unit": "block", "quantity": "mean log-odds change", "reference": np.nan, "other": np.nan,
                    "value": _mean_boot[("pud-cs", "block")][1] - _mean_boot[("pud-espt", "block")][1], "ci95_lo": lo, "ci95_hi": hi, "p_boot": boot_p(bd_)})
xsum = pd.DataFrame(xs_rows)
xsum.to_csv(os.path.join(C_RES, "xsource_summary.csv"), index=False)

# the pair-level results of the control with documents as resampling units on the held-out side; the official windows
# keep blocks. A block belongs to the text of its first sentence, so the units are the documents and texts that hold the
# first sentence of at least one held-out block: 20 Czech documents and 126 of the 165 held-out Slovak texts (n_docs).
cpd_rows = []
for g, a, b in GAINS:
    if g not in _ORD + _PAR:
        continue
    a0, b0, a1, b1 = KC("held", "official", a), KC("held", "official", b), KC("held", "held", a), KC("held", "held", b)
    if any(k not in pred for k in a0 + b0 + a1 + b1):
        continue
    bd_ = _LOR(_pair_b(a1, "doc"), _pair_b(b1, "doc")) - _LOR(_pair_b(a0), _pair_b(b0))
    lo, hi = _ci(bd_)
    cpd_rows.append({"quantity": "change of the log-odds difference", "name": g, "value": float(_LOR(_pair_e(a1), _pair_e(b1))) - float(_LOR(_pair_e(a0), _pair_e(b0))),
                     "ci95_lo": lo, "ci95_hi": hi, "p_boot": boot_p(bd_)})
for mo in ALLM:
    k0, k1 = KC("held", "official", mo), KC("held", "held", mo)
    if any(k not in pred for k in k0 + k1):
        continue
    br = (1 - _pair_b(k0)) / np.maximum(1 - _pair_b(k1, "doc"), 1e-9)
    lo, hi = _ci(br)
    cpd_rows.append({"quantity": "error factor", "name": mo, "value": (1 - _pair_e(k0)) / (1 - _pair_e(k1)), "ci95_lo": lo, "ci95_hi": hi,
                     "p_boot": boot_p(br - 1)})
cpd = pd.DataFrame(cpd_rows)
# Holm adjustment within the four changes of the gains from order, as for the block-level values (round 5)
cpd["p_holm_family"] = np.nan
_m = cpd.quantity.str.startswith("change") & cpd.name.isin(_ORD)
cpd.loc[_m, "p_holm_family"] = holm_adjust(cpd.loc[_m, "p_boot"].to_numpy())
cpd.to_csv(os.path.join(C_RES, "control_pair_docs.csv"), index=False)

# ---------------------------------------------------------------- round 5: Monte-Carlo error of two results at a threshold
# Two statements of the article lie within the Monte-Carlo error of a bootstrap with 20,000 replicates: the Holm-adjusted
# p-values of the two discriminative pair-level changes of the control (Sect. 5.7), and the upper end of the interval of
# the change of the log-odds gain of the HMM on the Czech windows of PUD (Table 9). The scheme of the article is repeated
# with MC_G further generators (seeds [20261212, 5, g]); for each of them the block counts of the five strata involved are
# drawn again, R replicates each. Per generator and for all replicates pooled: the bootstrap p-values of the four
# pair-level changes and their Holm adjustment within the four, and the interval of the change on Czech PUD. Nothing else
# in this script uses these generators, so the results of the article are those of the first generator, unchanged.
MC_G = int(os.environ.get("LID_MC_G", "30"))
_MC_STRATA = [("ud", "cs"), ("ud", "sk"), ("ctrl-held", "cs"), ("ctrl-held", "sk"), ("pud", "cs")]


def _mc_stats():
    out = {}
    for g, a, b in GAINS:
        if g in _ORD:
            out[g] = (_LOR(_pair_b(KC("held", "held", a)), _pair_b(KC("held", "held", b)))
                      - _LOR(_pair_b(KC("held", "official", a)), _pair_b(KC("held", "official", b))))
    out["hmm@pud-cs"] = (_LOR(_bm(_X("HMM", "pud"), ("cs",)), _bm(_X("NB", "pud"), ("cs",)))
                         - _LOR(_bm(_X("HMM", "insrc"), ("cs",)), _bm(_X("NB", "insrc"), ("cs",))))
    return out


def _mc_row(gen, st):
    ph = holm_adjust([boot_p(st[g]) for g in _ORD])
    lo, hi = np.percentile(st["hmm@pud-cs"], [2.5, 97.5])
    return {"generator": gen, "replicates": len(st["hmm@pud-cs"]), **{f"p_holm_{g}": v for g, v in zip(_ORD, ph)},
            "hmm_pud_cs_lo": lo, "hmm_pud_cs_hi": hi}


mc_rows = []
if MC_G > 0 and all(k in pred for g, a, b in GAINS if g in _ORD for mo in (a, b) for k in KC("held", "held", mo) + KC("held", "official", mo)) \
        and all(k in pred for mo in ("HMM", "NB") for t in ("pud", "insrc") for k in _X(mo, t)):
    _first = _mc_stats()  # the replicates of the article
    mc_rows.append(_mc_row("article", _first))
    _saved_counts, _saved_cache, _pool = counts, _acc_cache, {k: [] for k in _first}
    for g_ in range(MC_G):
        _r = np.random.default_rng([20261212, 5, g_])
        counts = dict(_saved_counts)
        for k in _MC_STRATA:
            counts[k] = np.stack([np.bincount(_r.integers(0, n_blocks[k], n_blocks[k]), minlength=n_blocks[k]) for _ in range(R)]).astype(np.float32)
        _acc_cache = {}
        _st = _mc_stats()
        mc_rows.append(_mc_row(str(g_), _st))
        for k, v in _st.items():
            _pool[k].append(v)
    counts, _acc_cache = _saved_counts, _saved_cache
    mc_rows.append(_mc_row("pooled", {k: np.concatenate(v) for k, v in _pool.items()}))
    del _pool, _st
mce = pd.DataFrame(mc_rows)
mce.to_csv(os.path.join(C_RES, "mc_error.csv"), index=False)

# Czech windows of FicTree by work: are the windows assigned to Slovak spread over the eight works?
fw_rows = []
_fdoc = np.array(block_doc[("fictree", "cs")])
for mo in ALLM:
    ks = _X(mo, "fictree")
    if any(k not in pred for k in ks):
        continue
    yy, pp, bb = (np.concatenate([pred[k][f_] for k in ks]) for f_ in ("y", "pred", "blocks"))
    for w_ in dict.fromkeys(_fdoc.tolist()):
        mw = (yy == "cs") & (_fdoc[bb] == w_)
        fw_rows.append({"model": mo, "work": w_, "windows": int(mw.sum()), "to_slovak": 100 * float(np.mean(pp[mw] == "sk")),
                        "errors": 100 * float(np.mean(pp[mw] != "cs"))})
fw = pd.DataFrame(fw_rows)
fw.to_csv(os.path.join(C_RES, "fictree_by_work.csv"), index=False)

# ---------------------------------------------------------------- round 2: how much the HMMs use order
# Mean total-variation distance between the rows of a transition matrix and its stationary distribution (weighted by
# that distribution): 0 if every row equals it, in which case the HMM is a mixture of unigram models.
HMMP = os.path.join(W, ".cache", "paperC", "hmm_params")


def transition_spread(A):
    w_, v_ = np.linalg.eig(A.T)
    st = np.real(v_[:, np.argmax(np.real(w_))])
    st = np.abs(st) / np.abs(st).sum()
    return float((st * 0.5 * np.abs(A - st[None, :]).sum(axis=1)).sum())


ts_rows = []
for cond in ("len50", "nodiac50", "shuffle50"):
    for s_ in SEEDS:
        f_ = os.path.join(HMMP, f"{cond}_S64_s{s_}.npz")
        if not os.path.exists(f_):
            continue
        z_ = np.load(f_, allow_pickle=True)
        for i_, lang in enumerate([str(c_) for c_ in z_["classes"]]):
            ts_rows.append({"condition": cond, "seed": s_, "language": lang, "tv_from_stationary": transition_spread(z_[f"A_{i_}"])})
tsp = pd.DataFrame(ts_rows)
tsp.to_csv(os.path.join(C_RES, "hmm_transition_spread.csv"), index=False)

# ---------------------------------------------------------------- 2. seed overlap of the test windows
ov = []
for cond, (L, kind) in COND.items():
    S = [LE.get_sets(blocks, L, kind, s)["test"] for s in SEEDS]
    keys = [set(zip(ws.labels, ws.blocks, ws.texts)) for ws in S]
    bl = [set(zip(ws.labels, ws.blocks)) for ws in S]
    ov.append({"condition": cond, "windows_in_all_seeds": len(keys[0] & keys[1] & keys[2]) / len(S[0].texts),
               "windows_in_two_or_more": np.mean([sum(k in kk for kk in keys) >= 2 for k in keys[0]]),
               "blocks_used_per_seed": np.mean([len(b) for b in bl]),
               "blocks_in_all_seeds": len(bl[0] & bl[1] & bl[2]) / len(bl[0])})
ov = pd.DataFrame(ov)
# round 2: share of the test characters of one seed that also lie in a test window of another seed. A clean window
# is a substring of its block, so its position is recovered by searching the block (windows of one seed do not
# overlap; a window that occurs twice in its block is counted at its first position).
ch_rows = []
for cond in ("len20", "len50", "len100"):
    L, kind = COND[cond]
    cover = []
    for s_ in SEEDS:
        ws = LE.get_sets(blocks, L, kind, s_)["test"]
        cv = collections.defaultdict(set)
        for t_, l_, b_ in zip(ws.texts, ws.labels, ws.blocks):
            st = blocks[l_]["test"][b_].find(t_)
            assert st >= 0
            cv[l_].update((b_, i_) for i_ in range(st, st + L))
        cover.append(cv)
    row = {"condition": cond}
    tot_n = tot_s = 0
    for lang in LD.LANGS:
        n_ = s_n = 0
        for i_ in range(3):
            others = set().union(*[cover[j_][lang] for j_ in range(3) if j_ != i_])
            n_ += len(cover[i_][lang])
            s_n += len(cover[i_][lang] & others)
        row[f"chars_shared_{lang}"] = s_n / n_
        tot_n += n_
        tot_s += s_n
    row["chars_shared_all"] = tot_s / tot_n
    ch_rows.append(row)
ov = ov.merge(pd.DataFrame(ch_rows), on="condition", how="left")
ov.to_csv(os.path.join(C_RES, "seed_overlap.csv"), index=False)

# ---------------------------------------------------------------- 3. observed characters
vs = []
for cond, (L, kind) in COND.items():
    for s in SEEDS:
        tr = LE.get_sets(blocks, L, kind, s)["train"]
        vs.append({"condition": cond, "seed": s, "observed_chars": len(set("".join(tr.texts)))})
tb = LD.transform_blocks(blocks, "translit")
for s in SEEDS:
    tr = LD.build_windows(tb, 50, LD.N_PER_LANG, seed=s)["train"]
    vs.append({"condition": "translit50", "seed": s, "observed_chars": len(set("".join(tr.texts)))})
vs = pd.DataFrame(vs)
vs.to_csv(os.path.join(C_RES, "vocab_sizes.csv"), index=False)

# ---------------------------------------------------------------- 4. divergence with a within-language baseline
dv = []
for s in SEEDS:
    for kind in ("clean", "nodiac"):
        tr = LE.get_sets(blocks, 50, kind, s)["train"]
        by = collections.defaultdict(list)
        for t, l in zip(tr.texts, tr.labels):
            by[l].append(t)
        r = random.Random(17 + s)
        halves = {}
        for lang, txt in by.items():
            idx = list(range(len(txt)))
            r.shuffle(idx)
            halves[lang] = ([txt[i] for i in idx[: len(idx) // 2]], [txt[i] for i in idx[len(idx) // 2:]])
        for a, b in LD.PAIRS:
            for order_ in (1, 2, 3):
                between = LA.jsd(LA._dist(by[a][: len(by[a]) // 2], order_), LA._dist(by[b][: len(by[b]) // 2], order_))
                within = np.mean([LA.jsd(LA._dist(halves[x][0], order_), LA._dist(halves[x][1], order_)) for x in (a, b)])
                dv.append({"seed": s, "kind": kind, "pair": f"{a}-{b}", "order": order_, "jsd_between": between,
                           "jsd_within": within, "jsd_excess": between - within})
dv = pd.DataFrame(dv)
dv.to_csv(os.path.join(C_RES, "pair_divergence_rev.csv"), index=False)

# ---------------------------------------------------------------- macros
ex = {}


def fmt_p(p):
    return "<0.001" if p < 0.0005 else f"={p:.3f}"


def num(x, d=1):
    """Number for the text: a minus sign in math mode, and no negative zero."""
    if pd.isna(x):
        return "n/a"
    v = round(float(x), d)
    if v == 0:
        v = 0.0
    s_ = f"{v:.{d}f}"
    return "$-$" + s_[1:] if s_.startswith("-") else s_


def numb(x, d=1):
    """An interval bound: like num, but with more decimals when a bound that is not zero would print as zero,
    so that the reader can see on which side of zero it lies."""
    for dd in (d, d + 1, d + 2):
        t = num(x, dd)
        if float(t.replace("$-$", "-")) != 0 or float(x) == 0:
            return t
    return t


def numr(x, d=1):
    """A bound of a ratio: like num, but with more decimals when a bound that is not one would print as one, so
    that the reader can see on which side of one it lies."""
    for dd in (d, d + 1, d + 2):
        t = num(x, dd)
        if float(t.replace("$-$", "-")) != 1 or float(x) == 1:
            return t
    return t


for _, r_ in bc.iterrows():
    k = r_.contrast
    ex[f"Cb@{k}@diff"] = num(r_["diff"])
    ex[f"Cb@{k}@absdiff"] = num(abs(r_["diff"]))
    ex[f"Cb@{k}@lo"] = numb(r_.ci95_lo)
    ex[f"Cb@{k}@hi"] = numb(r_.ci95_hi)
    ex[f"Cb@{k}@lo90"] = numb(r_.ci90_lo)
    ex[f"Cb@{k}@hi90"] = numb(r_.ci90_hi)
    ex[f"Cb@{k}@p"] = fmt_p(r_.p_boot)
    if pd.notna(r_.p_holm):
        ex[f"Cb@{k}@pholm"] = fmt_p(r_.p_holm)
    if pd.notna(r_.rer):
        ex[f"Cb@{k}@rer"] = num(r_.rer, 0)
        ex[f"Cb@{k}@rerlo"] = numb(r_.rer_lo, 0)
        ex[f"Cb@{k}@rerhi"] = numb(r_.rer_hi, 0)
        ex[f"Cb@{k}@lor"] = num(r_.logodds, 2)
        ex[f"Cb@{k}@lorlo"] = numb(r_.logodds_lo, 2)
        ex[f"Cb@{k}@lorhi"] = numb(r_.logodds_hi, 2)
        ex[f"Cb@{k}@acca"] = num(r_.acc_a)
        ex[f"Cb@{k}@accb"] = num(r_.acc_b)
        # error ratio: how many times more errors model b makes than model a
        ex[f"Cb@{k}@eratio"] = num((100 - r_.acc_b) / (100 - r_.acc_a), 2) if r_.acc_a < 100 else "n/a"
    ex[f"Cb@{k}@equiv"] = "yes" if r_.equivalent else "no"
# ranges of the diacritic effects within each family (points, error ratio, log-odds)
FAM = {"free": ["NB", "LR-uni", "LR-uni-tfidf", "MLP-uni"], "aware": ["MC1", "LR-12", "MC2", "LR-ngram", "HMM"]}
for st in ("retrained", "shift"):
    for fam, mods in FAM.items():
        sub = bc[bc.contrast.isin([f"diac_{st}@{mo}" for mo in mods])]
        if len(sub) < 2:
            continue
        er = (100 - sub.acc_b) / (100 - sub.acc_a)
        for nm, vals, d in (("pts", sub["diff"], 1), ("eratio", er, 2), ("lor", sub.logodds, 2)):
            ex[f"Cdiac@{st}@{fam}@{nm}min"] = num(vals.min(), d)
            ex[f"Cdiac@{st}@{fam}@{nm}max"] = num(vals.max(), d)
for fam, mods in FAM.items():
    sub = bc[bc.contrast.isin([f"diac_mix_on_clean@{mo}" for mo in mods])]
    if len(sub):
        ex[f"Cmixcost@{fam}@max"] = num((-sub["diff"]).max())
    sub = bc[bc.contrast.isin([f"diac_mix_vs_stripped@{mo}" for mo in mods])]
    if len(sub):
        ex[f"Cmixgap@{fam}@max"] = num(sub["diff"].max())
_mg = bc[bc.contrast.str.startswith("diac_mix_vs_stripped@") & ~bc.contrast.str.endswith("@NC")]  # the learned models
if len(_mg):
    ex["Cmixgapmax"] = num(_mg["diff"].max())
# length control: largest difference between training at 50 characters and training at the test length
_lc = bc[bc.contrast.str.match(r"lenctrl_len(20|100)@")]
_rest = _lc[~_lc.contrast.str.endswith(("@MC2", "@LR-uni-tfidf"))]
if len(_rest):
    ex["Clenctrlmax@rest"] = num(_rest["diff"].abs().max())
# shuffling and the order-free models: test predictions that differ from those on the original windows (three seeds)
for mo in ["NC", "NB", "LR-uni", "MLP-uni", "LR-uni-tfidf"]:
    ks = [(("main", "shuffle50", "shuffle50", s_, mo), ("main", "len50", "len50", s_, mo)) for s_ in SEEDS]
    if all(a_ in pred and b_ in pred for a_, b_ in ks):
        ex[f"Cshufdiff@{mo}"] = str(sum(int(np.sum(pred[a_]["pred"].astype(str) != pred[b_]["pred"].astype(str)))
                                        for a_, b_ in ks))
ex["Cshufdiffcount"] = str(sum(int(ex.get(f"Cshufdiff@{mo}", "0")) for mo in ["NC", "NB", "LR-uni", "MLP-uni"]))
# summaries used in the abstract and the contributions
_o = bc[bc.contrast.str.match(r"order_(disc_matched|disc_bigram|gen_bigram|gen_trigram)@len20")]
if len(_o):
    ex["Corderlen20min"] = num(_o["diff"].min(), 0)
    ex["Corderlen20max"] = num(_o["diff"].max(), 0)
_p = bc[bc.contrast.str.match(r"paradigm_(uni|bi|tri)@len(20|50|100)$")]
if len(_p):
    ex["Cparamax"] = num(_p["diff"].abs().max())
ex["Cnquoted"] = str(int(m))
# smallest Holm-adjusted p-value that this number of replicates and contrasts can give
ex["Cpholmmin"] = f"{int(m) * 2 / (R + 1):.3f}"
ex["Cnboot"] = f"{R:,}".replace(",", "{,}")
for _, r_ in ov.iterrows():
    ex[f"Cov@{r_.condition}@win3"] = f"{100 * r_.windows_in_all_seeds:.1f}"
    ex[f"Cov@{r_.condition}@win2"] = f"{100 * r_.windows_in_two_or_more:.1f}"
    ex[f"Cov@{r_.condition}@blk3"] = f"{100 * r_.blocks_in_all_seeds:.0f}"
for cond, g in vs.groupby("condition"):
    ex[f"Cvmin@{cond}"] = str(int(g.observed_chars.min()))
    ex[f"Cvmax@{cond}"] = str(int(g.observed_chars.max()))
dvs = dv.groupby(["kind", "pair", "order"])[["jsd_between", "jsd_within", "jsd_excess"]].agg(["mean", "std"])
for (kind, pair, order_), r_ in dvs.iterrows():
    for col in ("jsd_between", "jsd_within", "jsd_excess"):
        ex[f"Cjsd2@{pair}@{order_}@{kind}@{col.split('_')[1]}"] = f"{r_[(col, 'mean')]:.4f}"
# ---------------------------------------------------------------- round 2 macros
_FMT = {"pts": 1, "rer": 0, "lor": 2}
for _, r_ in sc.iterrows():
    d_ = _FMT[r_.scale]
    k = f"Cxs@{r_.source}@{r_.contrast}@{r_.scale}"
    ex[k + "@in"], ex[k + "@out"] = num(r_.gain_in_source, d_), num(r_.gain_other, d_)
    ex[k + "@chg"], ex[k + "@lo"], ex[k + "@hi"] = num(r_.change, d_), numb(r_.ci95_lo, d_), numb(r_.ci95_hi, d_)
for _, r_ in xer.iterrows():
    if r_.source.endswith("-cs-to-sk"):
        k = f"Ccssk@{r_.source.split('-')[0]}@{r_.model}"
        ex[k + "@in"], ex[k + "@out"] = num(r_.error_in_source), num(r_.error_other)
        ex[k + "@dlo"], ex[k + "@dhi"] = numb(r_.ci95_lo), numb(r_.ci95_hi)
    else:
        k = f"Cxe@{r_.source}@{r_.model}"
        ex[k + "@ratio"], ex[k + "@lo"], ex[k + "@hi"] = num(r_.ratio, 1), numr(r_.ci95_lo, 1), numr(r_.ci95_hi, 1)
_AW = ["MC1", "LR-12", "MC2", "LR-ngram", "HMM"]
_FR = ["NB", "LR-uni", "LR-uni-tfidf", "MLP-uni"]
for src in ("pud", "gsd", "fictree"):
    for fam, mods in (("aware", _AW), ("free", _FR)):
        sub = xer[(xer.source == src) & xer.model.isin(mods)]
        if len(sub):
            ex[f"Cxe@{src}@{fam}@ratiomin"], ex[f"Cxe@{src}@{fam}@ratiomax"] = num(sub.ratio.min(), 1), num(sub.ratio.max(), 1)
            ex[f"Cxe@{src}@{fam}@nexcl"] = str(int(((sub.ci95_lo > 1) | (sub.ci95_hi < 1)).sum()))
            ex[f"Cxe@{src}@{fam}@n"] = str(len(sub))
for _, r_ in rc.iterrows():
    for lang in LD.LANGS:
        ex[f"Crec@{r_.condition}@{r_.model}@{lang}"] = num(r_[f"recall_{lang}"])
        ex[f"Ctosis@{r_.condition}@{r_.model}@{lang}"] = num(r_[f"to_sister_{lang}"])
_SET = {"official, reference models": "offref", "official, control models": "offctl", "held-out documents": "held",
        "held-out works": "work", "official, work-control models": "offwork"}
for _, r_ in ct.iterrows():
    nm = _SET.get(r_.test_set, r_.test_set.replace("work ", "work-"))
    k = f"Cctl@{nm}@{r_.model}@{r_.language}@{r_.unit}"
    ex[k + "@rec"], ex[k + "@lo"], ex[k + "@hi"] = num(r_.recall), numb(r_.ci95_lo), numb(r_.ci95_hi)
for _, r_ in csc.iterrows():
    d_ = _FMT[r_.scale]
    k = f"Ccs@{r_.test_set}@{r_.language}@{r_.contrast}@{r_.scale}"
    ex[k + "@off"], ex[k + "@ctl"] = num(r_.gain_official, d_), num(r_.gain_control, d_)
    ex[k + "@offlo"], ex[k + "@offhi"] = numb(r_.off_lo, d_), numb(r_.off_hi, d_)
    ex[k + "@ctllo"], ex[k + "@ctlhi"] = numb(r_.ctl_lo, d_), numb(r_.ctl_hi, d_)
    ex[k + "@chg"], ex[k + "@lo"], ex[k + "@hi"] = num(r_.change, d_), numb(r_.ci95_lo, d_), numb(r_.ci95_hi, d_)
for _, r_ in cer.iterrows():
    k = f"Cce@{r_.test_set}@{r_.language}@{r_.model}"
    ex[k + "@ctl"], ex[k + "@off"] = num(r_.error_control), num(r_.error_official)
    ex[k + "@ratio"], ex[k + "@lo"], ex[k + "@hi"] = num(r_.ratio, 1), numr(r_.ci95_lo, 1), numr(r_.ci95_hi, 1)
for (ts_, lang), g_ in cer.groupby(["test_set", "language"]):
    for fam, mods in (("aware", _AW), ("free", _FR)):
        sub = g_[g_.model.isin(mods)]
        if len(sub):
            ex[f"Cce@{ts_}@{lang}@{fam}@ratiomin"], ex[f"Cce@{ts_}@{lang}@{fam}@ratiomax"] = num(sub.ratio.min(), 1), num(sub.ratio.max(), 1)
            ex[f"Cce@{ts_}@{lang}@{fam}@nexcl"] = str(int((sub.ci95_lo > 1).sum()))
            ex[f"Cce@{ts_}@{lang}@{fam}@n"] = str(len(sub))
if len(tsp):
    for cond, g_ in tsp.groupby("condition"):
        ex[f"Chmmtv@{cond}"] = f"{g_.tv_from_stationary.mean():.2f}"
        ex[f"Chmmtv@{cond}@min"], ex[f"Chmmtv@{cond}@max"] = f"{g_.tv_from_stationary.min():.2f}", f"{g_.tv_from_stationary.max():.2f}"
for _, r_ in ov.iterrows():
    if pd.notna(r_.get("chars_shared_all")):
        ex[f"Covc@{r_.condition}@all"] = f"{100 * r_.chars_shared_all:.0f}"
        for lang in LD.LANGS:
            ex[f"Covc@{r_.condition}@{lang}"] = f"{100 * r_[f'chars_shared_{lang}']:.0f}"
for (src, lang), nd in n_docs.items():
    ex[f"Cndocs@{src}@{lang}"] = str(nd)
def seed_diffs(ka, kb):
    """Accuracy difference (points) of two models for each seed."""
    return [100 * (float(np.mean(pred[a_]["pred"] == pred[a_]["y"])) - float(np.mean(pred[b_]["pred"] == pred[b_]["y"])))
            for a_, b_ in zip(ka, kb)]


def signed(x):
    t_ = num(x)
    return t_ if t_.startswith("$-$") or t_ == "0.0" else "+" + t_


# control: number of gains from order whose change between the test sets excludes zero (as a word, for the text)
_WORD = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four"}
for (ts_, lang, sc_), g_ in csc[csc.contrast.isin(["gen2", "disc2", "gen3", "disc3"])].groupby(["test_set", "language", "scale"]):
    ex[f"Cctlnexcl@{ts_}@{lang}@{sc_}"] = _WORD[int(((g_.ci95_lo > 0) | (g_.ci95_hi < 0)).sum())]
    ex[f"Cctlnpos@{ts_}@{lang}@{sc_}"] = _WORD[int((g_.change > 0).sum())]
# chain-initialised HMM after EM against MC1: change of recall by language
for cond in ("len50", "nodiac50"):
    a_ = rc[(rc.condition == cond) & (rc.model == "HMM-chaineq")]
    b_ = rc[(rc.condition == cond) & (rc.model == "MC1")]
    if len(a_) and len(b_):
        d_ = {lang: float(a_[f"recall_{lang}"].iloc[0] - b_[f"recall_{lang}"].iloc[0]) for lang in LD.LANGS}
        worst = min(d_, key=d_.get)
        ex[f"Cchaineqd@{cond}@worst"] = worst
        for lang, v_ in d_.items():
            ex[f"Cchaineqd@{cond}@{lang}"] = signed(v_)
        rest = [v_ for lang, v_ in d_.items() if lang != worst]
        ex[f"Cchaineqd@{cond}@othermin"], ex[f"Cchaineqd@{cond}@othermax"] = signed(min(rest)), signed(max(rest))
# stripped and transliterated windows of the pairs whose text is the same in both variants: largest difference
_tv = bc[bc.contrast.str.match(r"translit_vs_stripped@(es-pt|cs-sk)@")]
if len(_tv):
    _i = _tv["diff"].abs().idxmax()
    ex["Ctranslitsamplemax"] = num(abs(_tv.loc[_i, "diff"]))
    ex["Ctranslitsamplemaxat"] = _tv.loc[_i, "contrast"]
    ex["Ctranslitsamplenexcl"] = str(int(((_tv.ci95_lo > 0) | (_tv.ci95_hi < 0)).sum()))
    ex["Ctranslitsamplen"] = str(len(_tv))
# paradigm with re-tuned models on clean windows: the largest difference, and where it occurs
_pr = bc[bc.contrast.str.match(r"paradigm_(uni|bi|tri)_retuned@len(20|50|100)$")]
if len(_pr):
    _i = _pr["diff"].abs().idxmax()
    ex["Cparamaxretuned"] = num(abs(_pr.loc[_i, "diff"]))
    ex["Cparamaxretunedat"] = _pr.loc[_i, "contrast"]
    ex["Cparanequivretuned"] = str(int(_pr.equivalent.sum()))
    ex["Cparanretuned"] = str(len(_pr))


for nm_, ka, kb in (("hmm32_mc1@nodiac50", K("main", "nodiac50", "HMM-32"), K("main", "nodiac50", "MC1")),
                    ("hmm_mc1@len50", K("main", "len50", "HMM"), K("main", "len50", "MC1")),
                    ("hmm_mc1@len20", K("main", "len20", "HMM"), K("main", "len20", "MC1")),
                    ("hmm_mc1@nodiac50", K("main", "nodiac50", "HMM"), K("main", "nodiac50", "MC1")),
                    ("hmmchaineq_mc1@len50", K("main", "len50", "HMM-chaineq"), K("main", "len50", "MC1")),
                    ("hmmchaineq_mc1@nodiac50", K("main", "nodiac50", "HMM-chaineq"), K("main", "nodiac50", "MC1")),
                    ("hmm128_hmm64@len50", K("main", "len50", "HMM-128"), K("main", "len50", "HMM")),
                    ("hmm64_mc2@len50", K("main", "len50", "HMM"), K("main", "len50", "MC2"))):
    if all(k_ in pred for k_ in ka + kb):
        ds_ = seed_diffs(ka, kb)
        ex[f"Cseed@{nm_}@list"] = ", ".join(signed(v_) for v_ in ds_[:-1]) + " and " + signed(ds_[-1])
        ex[f"Cseed@{nm_}@min"], ex[f"Cseed@{nm_}@max"] = signed(min(ds_)), signed(max(ds_))
        ex[f"Cseed@{nm_}@npos"] = str(sum(v_ > 0 for v_ in ds_))
# ---------------------------------------------------------------- round 3 macros
for _, r_ in xl.iterrows():
    d_ = _FMT[r_.scale]
    k = f"Cxl@{r_.subset}@{r_.contrast}@{r_.scale}" + ("@doc" if r_.unit == "doc" else "")
    ex[k + "@in"], ex[k + "@out"] = num(r_.gain_in_source, d_), num(r_.gain_other, d_)
    ex[k + "@chg"], ex[k + "@lo"], ex[k + "@hi"] = num(r_.change, d_), numb(r_.ci95_lo, d_), numb(r_.ci95_hi, d_)
    ex[k + "@p"] = fmt_p(r_.p_boot)
    if pd.notna(r_.p_holm_table):
        ex[k + "@ph"] = fmt_p(r_.p_holm_table)
for _, r_ in xle.iterrows():
    u_ = "@doc" if r_.unit == "doc" else ""
    if r_.quantity == "error factor":
        k = f"Cxf@{r_.subset}@{r_.model}{u_}"
        ex[k + "@ratio"], ex[k + "@lo"], ex[k + "@hi"] = num(r_.value, 1), numr(r_.ci95_lo, 1), numr(r_.ci95_hi, 1)
        ex[k + "@in"], ex[k + "@out"] = num(r_.in_source), num(r_.other)
    else:
        k = f"Ccs2sk@{r_.subset}@{r_.model}{u_}"
        ex[k + "@in"], ex[k + "@out"], ex[k + "@d"] = num(r_.in_source), num(r_.other), num(r_.value)
        ex[k + "@lo"], ex[k + "@hi"] = numb(r_.ci95_lo), numb(r_.ci95_hi)
_xf = xle[(xle.quantity == "error factor") & (xle.unit == "block")]
for sub_, g_ in _xf.groupby("subset"):
    for fam, mods in (("aware", _AW), ("free", _FR), ("gen", ["MC1", "MC2", "HMM"]), ("disc", ["LR-12", "LR-ngram"])):
        t_ = g_[g_.model.isin(mods)]
        if len(t_):
            ex[f"Cxf@{sub_}@{fam}@min"], ex[f"Cxf@{sub_}@{fam}@max"] = num(t_.value.min(), 1), num(t_.value.max(), 1)
            ex[f"Cxf@{sub_}@{fam}@nexcl"] = _WORD.get(int(((t_.ci95_lo > 1) | (t_.ci95_hi < 1)).sum()), str(int(((t_.ci95_lo > 1) | (t_.ci95_hi < 1)).sum())))
_xb = xl[(xl.unit == "block") & (xl.scale == "lor")]
ex["Cxlholm@n"] = str(len(_xb))
ex["Cxlholm@nsig"] = _WORD.get(int((_xb.p_holm_table < 0.05).sum()), str(int((_xb.p_holm_table < 0.05).sum())))
ex["Cxlholm@nexcl"] = str(int(((_xb.ci95_lo > 0) | (_xb.ci95_hi < 0)).sum()))
ex["Cxlholm@minp"] = fmt_p(_xb.p_holm_table.min())
for _, r_ in cpl.iterrows():
    if r_.quantity == "pair accuracy":
        k = f"Ccp@{r_.test_set}@{r_.model}"
        ex[k + "@acc"], ex[k + "@lo"], ex[k + "@hi"] = num(r_.value), numb(r_.ci95_lo), numb(r_.ci95_hi)
    else:
        k = f"Ccpf@{r_.model}"
        ex[k + "@ratio"], ex[k + "@lo"], ex[k + "@hi"] = num(r_.value, 1), numr(r_.ci95_lo, 1), numr(r_.ci95_hi, 1)
_pf = cpl[cpl.quantity == "error factor"].set_index("model")
for fam, mods in (("aware", _AW), ("free", _FR)):
    t_ = _pf.loc[[m_ for m_ in mods if m_ in _pf.index]]
    if len(t_):
        ex[f"Ccpf@{fam}@min"], ex[f"Ccpf@{fam}@max"] = num(t_.value.min(), 1), num(t_.value.max(), 1)
        ex[f"Ccpf@{fam}@nexcl"] = _WORD.get(int((t_.ci95_lo > 1).sum()), str(int((t_.ci95_lo > 1).sum())))
for _, r_ in cpg.iterrows():
    d_ = _FMT[r_.scale]
    k = f"Ccpg@{r_.contrast}@{r_.scale}"
    ex[k + "@off"], ex[k + "@offlo"], ex[k + "@offhi"] = num(r_.gain_official, d_), numb(r_.off_lo, d_), numb(r_.off_hi, d_)
    ex[k + "@held"], ex[k + "@heldlo"], ex[k + "@heldhi"] = num(r_.gain_held, d_), numb(r_.held_lo, d_), numb(r_.held_hi, d_)
    ex[k + "@chg"], ex[k + "@lo"], ex[k + "@hi"], ex[k + "@p"] = num(r_.change, d_), numb(r_.ci95_lo, d_), numb(r_.ci95_hi, d_), fmt_p(r_.p_boot)
    ex[k + "@ref"], ex[k + "@reflo"], ex[k + "@refhi"] = num(r_.gain_official_ref, d_), numb(r_.ref_lo, d_), numb(r_.ref_hi, d_)
    if pd.notna(r_.p_holm_family):
        ex[k + "@ph"] = fmt_p(r_.p_holm_family)
for _, r_ in csc.iterrows():
    k = f"Ccs@{r_.test_set}@{r_.language}@{r_.contrast}@{r_.scale}"
    ex[k + "@p"] = fmt_p(r_.p_boot)
    if pd.notna(r_.p_holm_family):
        ex[k + "@ph"] = fmt_p(r_.p_holm_family)
_c8 = csc[(csc.test_set == "held") & csc.contrast.isin(_ORD) & (csc.scale == "lor")]
ex["Cctlholm@lang@nsig"] = _WORD.get(int((_c8.p_holm_family < 0.05).sum()), "?")
ex["Cctlholm@lang@nexcl"] = _WORD.get(int(((_c8.ci95_lo > 0) | (_c8.ci95_hi < 0)).sum()), "?")
_c4 = cpg[cpg.contrast.isin(_ORD) & (cpg.scale == "lor")]
ex["Cctlholm@pair@nsig"] = _WORD.get(int((_c4.p_holm_family < 0.05).sum()), "?")
ex["Cctlholm@pair@nexcl"] = _WORD.get(int(((_c4.ci95_lo > 0) | (_c4.ci95_hi < 0)).sum()), "?")
ex["Cctlholm@pair@maxp"] = fmt_p(_c4.p_holm_family.max())
# ---------------------------------------------------------------- round 4 macros
for fam_, g_ in chf.groupby("family"):
    ex[f"Cctlfam@{fam_}@n"] = str(int(g_.n_tests.iloc[0]))
    ex[f"Cctlfam@{fam_}@nsig"] = _WORD.get(int((g_.p_holm < 0.05).sum()), "?")
    ex[f"Cctlfam@{fam_}@minp"], ex[f"Cctlfam@{fam_}@maxp"] = fmt_p(g_.p_holm.min()), fmt_p(g_.p_holm.max())
    for _, r_ in g_.iterrows():
        ex[f"Cctlfam@{fam_}@{r_.contrast}@ph"] = fmt_p(r_.p_holm)
_QK = {"mean log-odds change": ("mlor", 2), "error-factor ratio": ("efr", 2), "override": ("ovr", 2), "both": ("both", 2)}
for _, r_ in xsum.iterrows():
    q_, d_ = _QK[r_.quantity]
    k = f"Cxm@{r_.test_set.replace(' ', '-')}@{q_}" + ("@doc" if r_.unit == "doc" else "")
    _fb = numr if q_ == "efr" else numb
    ex[k + "@v"], ex[k + "@lo"], ex[k + "@hi"], ex[k + "@p"] = num(r_.value, d_), _fb(r_.ci95_lo, d_), _fb(r_.ci95_hi, d_), fmt_p(r_.p_boot)
    if pd.notna(r_.reference):
        ex[k + "@ref"], ex[k + "@oth"] = num(r_.reference, d_), num(r_.other, d_)
for ts_ in xsum.test_set.unique():
    t_ = xsum[(xsum.test_set == ts_) & (xsum.unit == "block")].set_index("quantity")
    if "override" in t_.index and t_.loc["override", "value"] + t_.loc["both", "value"] > 0:
        ex[f"Cxm@{ts_}@ovrshare"] = num(100 * t_.loc["override", "value"] / (t_.loc["override", "value"] + t_.loc["both", "value"]), 0)
for _, r_ in cpd.iterrows():
    k = ("Ccpd@chg@" if r_.quantity.startswith("change") else "Ccpd@fac@") + r_["name"]
    d_, _fb = (2, numb) if r_.quantity.startswith("change") else (1, numr)
    ex[k + "@v"], ex[k + "@lo"], ex[k + "@hi"] = num(r_.value, d_), _fb(r_.ci95_lo, d_), _fb(r_.ci95_hi, d_)
_cf = cpd[cpd.quantity == "error factor"].set_index("name")
for fam, mods in (("aware", AW5), ("free", FR4)):
    t_ = _cf.loc[[m_ for m_ in mods if m_ in _cf.index]]
    ex[f"Ccpd@fac@{fam}@nexcl"] = {**_WORD, 5: "five"}.get(int((t_.ci95_lo > 1).sum()), str(int((t_.ci95_lo > 1).sum())))
    ex[f"Ccpd@fac@{fam}@lomin"] = numr(t_.ci95_lo.min(), 1)
_cc = cpd[cpd.quantity.str.startswith("change") & cpd.name.isin(_ORD)]
ex["Ccpd@chg@ord@nexcl"] = _WORD.get(int((_cc.ci95_lo > 0).sum()), "?")
ex["Ccpd@chg@ord@lomin"] = numb(_cc.ci95_lo.min(), 2)
# ---------------------------------------------------------------- round 5 macros
for _, r_ in _cc.iterrows():
    ex[f"Ccpd@chg@{r_['name']}@ph"] = fmt_p(r_.p_holm_family)
ex["Ccpd@chg@ord@nsig"] = _WORD.get(int((_cc.p_holm_family < 0.05).sum()), "?")
if len(mce):
    _g = mce[~mce.generator.isin(["article", "pooled"])]
    _pl = mce[mce.generator == "pooled"].iloc[0]
    ex["Cmc@G"] = str(len(_g))
    ex["Cmc@R"] = f"{int(_pl.replicates):,}".replace(",", "{,}")
    for g in _ORD:
        c_ = f"p_holm_{g}"
        ex[f"Cmc@pair4@{g}@min"], ex[f"Cmc@pair4@{g}@max"] = f"{_g[c_].min():.3f}", f"{_g[c_].max():.3f}"
        ex[f"Cmc@pair4@{g}@mean"], ex[f"Cmc@pair4@{g}@pooled"] = f"{_g[c_].mean():.3f}", fmt_p(_pl[c_])
        ex[f"Cmc@pair4@{g}@nabove"] = str(int((_g[c_] >= 0.05).sum()))
    ex["Cmc@pair4@nabove"] = str(int((_g[[f"p_holm_{g}" for g in _ORD]].max(axis=1) >= 0.05).sum()))
    ex["Cmc@hmmpud@hi@min"], ex["Cmc@hmmpud@hi@max"] = num(_g.hmm_pud_cs_hi.min(), 3), num(_g.hmm_pud_cs_hi.max(), 3)
    ex["Cmc@hmmpud@hi@pooled"] = num(_pl.hmm_pud_cs_hi, 3)
    ex["Cmc@hmmpud@lo@pooled"] = num(_pl.hmm_pud_cs_lo, 2)
    ex["Cmc@hmmpud@nexcl"] = str(int((_g.hmm_pud_cs_hi < 0).sum()))
# Czech error factors in the control (official windows over held-out Czech documents), by family
_cz = cer[(cer.test_set == "held") & (cer.language == "cs")].set_index("model")
for fam, mods in (("aware", AW5), ("free", FR4)):
    t_ = _cz.loc[[m_ for m_ in mods if m_ in _cz.index]]
    ex[f"Ccecs@{fam}@min"], ex[f"Ccecs@{fam}@max"] = num(t_.ratio.min(), 1), num(t_.ratio.max(), 1)
# FicTree by work: share of the Czech windows assigned to Slovak by the order-aware models
_W9 = {**_WORD, 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
_fa = fw[fw.model.isin(AW5)]
_top = _fa.groupby("work").to_slovak.max().idxmax()  # the work with the largest share for any order-aware model
_ins = [100 * _em(_X(m_, "insrc"), ("cs",), "block", "sk") for m_ in AW5]
ex["Cfw@nworks"] = _W9.get(_fa.work.nunique(), str(_fa.work.nunique()))
ex["Cfw@rest@n"] = _W9.get(_fa.work.nunique() - 1, str(_fa.work.nunique() - 1))
ex["Cfw@top@windows"] = str(int(_fa[_fa.work == _top].windows.iloc[0]))
ex["Cfw@top@min"], ex["Cfw@top@max"] = num(_fa[_fa.work == _top].to_slovak.min(), 0), num(_fa[_fa.work == _top].to_slovak.max(), 0)
ex["Cfw@rest@min"], ex["Cfw@rest@max"] = num(_fa[_fa.work != _top].to_slovak.min(), 0), num(_fa[_fa.work != _top].to_slovak.max(), 0)
ex["Cfw@insrc@min"], ex["Cfw@insrc@max"], ex["Cfw@insrc@mean"] = num(min(_ins)), num(max(_ins)), num(float(np.mean(_ins)))
ex["Cfw@nabove"] = _W9.get(int((_fa.groupby("work").to_slovak.mean() > float(np.mean(_ins))).sum()), "?")
# share of the additional Czech errors on another source that are windows assigned to Slovak
for sub_ in ("pud-cs", "fictree-cs"):
    t_ = xle[(xle.subset == sub_) & (xle.unit == "block")]
    ef_, cs_ = t_[t_.quantity == "error factor"].set_index("model"), t_[t_.quantity == "cs-to-sk"].set_index("model")
    sh_ = {m_: (cs_.loc[m_, "other"] - cs_.loc[m_, "in_source"]) / (ef_.loc[m_, "other"] - ef_.loc[m_, "in_source"]) for m_ in AW5}
    for m_, v_ in sh_.items():
        ex[f"Caddsk@{sub_}@{m_}"] = num(100 * v_, 0)
    for fam, mods in (("gen", ["MC1", "MC2", "HMM"]), ("disc", ["LR-12", "LR-ngram"]), ("aware", AW5)):
        ex[f"Caddsk@{sub_}@{fam}@min"], ex[f"Caddsk@{sub_}@{fam}@max"] = num(100 * min(sh_[m_] for m_ in mods), 0), num(100 * max(sh_[m_] for m_ in mods), 0)
# losses in points on text from another source, by family (Czech PUD, Czech FicTree, and the control over the pair)
for sub_ in ("pud-cs", "fictree-cs", "pud-espt", "gsd-espt", "gsd-es", "gsd-pt"):
    t_ = xle[(xle.subset == sub_) & (xle.unit == "block") & (xle.quantity == "error factor")].set_index("model")
    for fam, mods in (("aware", AW5), ("free", FR4)):
        l_ = [t_.loc[m_, "other"] - t_.loc[m_, "in_source"] for m_ in mods if m_ in t_.index]
        if l_:
            ex[f"Cxloss@{sub_}@{fam}@min"], ex[f"Cxloss@{sub_}@{fam}@max"] = num(min(l_)), num(max(l_))
_pa = cpl[cpl.quantity == "pair accuracy"].pivot_table(index="model", columns="test_set", values="value")
for fam, mods in (("aware", AW5), ("free", FR4)):
    l_ = [_pa.loc[m_, "held"] - _pa.loc[m_, "offctl"] for m_ in mods if m_ in _pa.index]
    ex[f"Ccploss@{fam}@min"], ex[f"Ccploss@{fam}@max"] = num(min(l_)), num(max(l_))
# the first control: how many of the held-out Slovak blocks are passages of the four prose works
_cd = json.load(open(os.path.join(C_RES, "control_design.json")))
_hb = _cd["held"]["sk"]["held_blocks_by_source"]
ex["Cctlh@sk@fourworks"] = str(sum(_hb.get(w_, 0) for w_ in WORKS))
ex["Cctlh@sk@fourworks@list"] = ", ".join(str(v_) for v_ in sorted((_hb.get(w_, 0) for w_ in WORKS), reverse=True))
# Slovak recall of naive Bayes on the official windows for the models of the second control
_wk = ct[(ct.test_set == "official, work-control models") & (ct.language == "sk")].set_index("model")
for m_ in _wk.index:
    ex[f"Cctlw@off@{m_}@sk"] = num(_wk.loc[m_, "recall"])
# Slovak recall of the HMM against naive Bayes on the official windows, for the control models and for the reference
# models, by seed (the two sets of models differ in their Czech and Slovak training windows)
for tag_, ka, kb in (("offctl", KC("held", "official", "HMM"), KC("held", "official", "NB")),
                     ("offref", K("main", "len50", "HMM"), K("main", "len50", "NB"))):
    if all(k_ in pred for k_ in ka + kb):
        ds_ = [100 * (float(np.mean(pred[a_]["pred"][pred[a_]["y"] == "sk"] == "sk")) - float(np.mean(pred[b_]["pred"][pred[b_]["y"] == "sk"] == "sk")))
               for a_, b_ in zip(ka, kb)]
        ex[f"Cseedsk@hmmnb@{tag_}@list"] = ", ".join(signed(v_) for v_ in ds_[:-1]) + " and " + signed(ds_[-1])
json.dump(ex, open(os.path.join(C_RES, "extra_macros_rev.json"), "w"), indent=1)
pd.set_option("display.width", 250)
print(bc[["contrast", "diff", "ci95_lo", "ci95_hi", "p_boot", "p_holm", "rer", "logodds", "equivalent"]].round(3).to_string())
print(ov.round(3).to_string())
print(vs.groupby("condition").observed_chars.agg(["min", "max"]))
print(dvs.round(4).to_string())
