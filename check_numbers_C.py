"""Independent recomputation for Paper C (run by check_numbers.py; uses its macros, res, check and fail).

Accuracies from the run CSVs (first-version runs of the order-free models, MC1 and LR-ngram; every run added in the
revisions; OpenLID-v3), independently of the report script, which scores the saved predictions; point estimates of
the quoted contrasts; within-pair accuracies and losses on other treebanks from the saved predictions; Holm-adjusted
p-values from the bootstrap p-values; recall per language, the Czech/Slovak control and the scales of the
cross-treebank contrasts.
"""
# revised manuscript: accuracies from the run CSVs (first-version runs of the order-free models, MC1 and
# LR-ngram; every run added in the revision; OpenLID-v3), independently of the report script, which
# scores the saved predictions
import numpy as np
old = pd.read_csv(os.path.join(res, "results_runs.csv"))
old = old[old.model.isin(["NC", "NB", "LR-uni", "MLP-uni", "MC1", "LR-ngram"])
          & ~((old.model == "LR-ngram") & (old.condition == "shuffle50"))]  # superseded in the revision
old = old.assign(setting="main", train_cond=old.condition, test_set=old.condition)
rev = pd.read_csv(os.path.join(res, "results_runs_revision.csv"))
ol = pd.read_csv(os.path.join(res, "openlid_v3_runs.csv"))
ol["model"] = ol["model"].map({"OpenLID-v3 (closed6)": "OL-closed", "OpenLID-v3 (open)": "OL-open"})
ol = ol.assign(setting="main", train_cond=ol.condition, test_set=ol.condition)
cols = ["setting", "train_cond", "test_set", "seed", "model", "accuracy"]
allr = pd.concat([old[cols], rev[cols], ol[cols]], ignore_index=True)
pref = {"main": "Cacc", "retuned": "Cracc", "lenctrl": "Clcacc", "shift": "Cshacc", "mix": "Cmixacc",
        "xsource": "Cxsacc"}
acc = allr.groupby(["setting", "train_cond", "test_set", "model"]).accuracy.agg(["mean", "count"]).reset_index()
for r in acc.itertuples():
    if r.setting in pref and r.count == 3:
        check(f"{pref[r.setting]}@{r.test_set}@{r.model}", 100 * r.mean)
A = {(r.setting, r.train_cond, r.test_set, r.model): 100 * r.mean for r in acc.itertuples()}
# point estimates of the quoted contrasts (mean over seeds of the accuracy difference)
pairs = {"order_disc_matched": ("LR-ngram", "LR-uni-tfidf"), "order_disc_bigram": ("LR-12", "LR-uni-tfidf"),
         "order_gen_bigram": ("MC1", "NB"), "order_gen_trigram": ("MC2", "NB"),
         "paradigm_uni": ("LR-uni-tfidf", "NB"), "paradigm_bi": ("LR-12", "MC1"),
         "paradigm_tri": ("LR-ngram", "MC2"), "hmm_mc1": ("HMM", "MC1"), "openlid_lrngram": ("OL-closed", "LR-ngram")}
for key, (a, b) in pairs.items():
    for c in ["len20", "len50", "len100", "nodiac50", "shuffle50"]:
        if ("main", c, c, a) in A and ("main", c, c, b) in A:
            check(f"Cb@{key}@{c}@diff", A[("main", c, c, a)] - A[("main", c, c, b)])
for mo in ["NB", "LR-uni", "LR-uni-tfidf", "MLP-uni", "MC1", "LR-12", "MC2", "LR-ngram", "HMM"]:
    if ("main", "len50", "len50", mo) in A and ("main", "nodiac50", "nodiac50", mo) in A:
        check(f"Cb@diac_retrained@{mo}@diff", A[("main", "len50", "len50", mo)] - A[("main", "nodiac50", "nodiac50", mo)])
    if ("lenctrl", "len50", "len50", mo) in A and ("shift", "len50", "nodiac50", mo) in A:
        check(f"Cb@diac_shift@{mo}@diff", A[("lenctrl", "len50", "len50", mo)] - A[("shift", "len50", "nodiac50", mo)])
# within-pair accuracy, recomputed from the saved predictions with separate code
wd = os.environ.get("CS_WORKDIR", "")


def pred_dir(sub):
    """Predictions: the folder of the package (predictions/preds, predictions/preds_rev) or the cache of a full run."""
    local = os.path.join(paper, "predictions", sub)
    if os.path.isdir(local):
        return local
    cache = os.path.join(wd, ".cache", "paperC", sub)
    if not os.path.isdir(cache):
        raise SystemExit(f"no predictions: neither {local} nor {cache} exists (set CS_WORKDIR or run from the package)")
    return cache


for name, val in macros.items():
    m_ = re.match(r"Cpair@(\w+)@([\w-]+)@(\w\w)-(\w\w)$", name)
    if not m_:
        continue
    cond, mo, l1, l2 = m_.groups()
    vals = []
    for seed in range(3):
        f_old = os.path.join(pred_dir("preds"), f"pred_{cond}_s{seed}_{mo}.npz")
        f_new = os.path.join(pred_dir("preds_rev"), f"main__{cond}__{cond}__s{seed}__{mo}.npz")
        f_ol = os.path.join(pred_dir("preds_rev"), f"openlid__none__{cond}__s{seed}__{mo}.npz")
        f = f_new if os.path.exists(f_new) else (f_ol if os.path.exists(f_ol) else
                                                (f_old if os.path.exists(f_old) and mo != "HMM" else None))
        if f is None:
            break
        z = np.load(f)
        y, p = z["y"].astype(str), z["pred"].astype(str)
        mk = (y == l1) | (y == l2)
        vals.append(np.mean(p[mk] == y[mk]))
    if len(vals) == 3:
        check(name, 100 * np.mean(vals))
# Holm-adjusted p-values of the quoted contrasts, recomputed from the bootstrap p-values
bc = pd.read_csv(os.path.join(res, "bootstrap_contrasts.csv"))
q = bc[bc.family.isin(["order", "paradigm", "hmm", "openlid", "shuffle", "source-did"])].sort_values("p_boot", kind="stable")
m_q, run_max = len(q), 0.0
for rank, r in enumerate(q.itertuples()):
    run_max = max(run_max, min(1.0, (m_q - rank) * r.p_boot))
    name = f"Cb@{r.contrast}@pholm"
    if name in macros:
        want = "<0.001" if run_max < 0.0005 else f"={run_max:.3f}"
        if macros[name] != want:
            fail(f"    MISMATCH {name}: macro {macros[name]} vs recomputed {want}")
if macros.get("Cnquoted") != str(m_q):
    fail(f"    MISMATCH Cnquoted: macro {macros.get('Cnquoted')} vs recomputed {m_q}")
# loss of accuracy on other treebanks against the in-source windows of the same languages, from the predictions
fam = {"free": ["NB", "LR-uni", "MLP-uni", "LR-uni-tfidf"], "aware": ["MC1", "LR-12", "MC2", "LR-ngram", "HMM"]}
for src, langs in (("pud", ("es", "pt", "cs")), ("gsd", ("es", "pt")), ("fictree", ("cs",))):
    for fname, mods in fam.items():
        loss = []
        for mo in mods:
            a_in, a_out = [], []
            for seed in range(3):
                zi = np.load(os.path.join(pred_dir("preds_rev"), f"xsource__len50__insrc__s{seed}__{mo}.npz"))
                zo = np.load(os.path.join(pred_dir("preds_rev"), f"xsource__len50__{src}__s{seed}__{mo}.npz"))
                yi, pi = zi["y"].astype(str), zi["pred"].astype(str)
                mk = np.isin(yi, langs)
                a_in.append(np.mean(pi[mk] == yi[mk]))
                a_out.append(np.mean(zo["pred"].astype(str) == zo["y"].astype(str)))
            loss.append(100 * (np.mean(a_in) - np.mean(a_out)))
        check(f"Cxsloss@{src}@{fname}@min", min(loss))
        check(f"Cxsloss@{src}@{fname}@max", max(loss))
# phrases that print two numbers which may coincide: every number in them must be a recomputed value
want_phrase = {"Cphrase@bigram50": [A[("main", "len50", "len50", "MC1")], A[("main", "len50", "len50", "LR-12")]],
               "Cphrase@lr1lenctrl": [A[("main", "len20", "len20", "LR-uni-tfidf")] - A[("lenctrl", "len50", "len20", "LR-uni-tfidf")],
                                      A[("main", "len100", "len100", "LR-uni-tfidf")] - A[("lenctrl", "len50", "len100", "LR-uni-tfidf")]]}
for name, vals in want_phrase.items():
    nums = [float(x) for x in re.findall(r"(?<![\w.])\d+\.\d+", macros.get(name, ""))]
    ok = bool(nums) and all(any(abs(n - v) < 0.051 for v in vals) for n in nums) and \
        (len(nums) == 2 or abs(round(vals[0], 1) - round(vals[1], 1)) < 1e-9)
    if not ok:
        fail(f"    MISMATCH {name}: '{macros.get(name)}' vs recomputed {[round(v, 2) for v in vals]}")
# ---------------------------------------------------------------- second revision
def load_pred(setting, train, test, seed, mo):
    f = os.path.join(pred_dir("preds_rev"), f"{setting}__{train}__{test}__s{seed}__{mo}.npz")
    if not os.path.exists(f) and setting == "main" and mo != "HMM":
        f = os.path.join(pred_dir("preds"), f"pred_{test}_s{seed}_{mo}.npz")
    if not os.path.exists(f):
        return None
    z = np.load(f)
    return z["y"].astype(str), z["pred"].astype(str)


def rate(setting, train, test, mo, lang=None, target=None):
    """Mean over the three seeds of the accuracy (or recall of `lang`, or share of its windows sent to `target`)."""
    out = []
    for seed in range(3):
        yp = load_pred(setting, train, test, seed, mo)
        if yp is None:
            return None
        y, p = yp
        mk = np.ones(len(y), bool) if lang is None else np.isin(y, lang if isinstance(lang, tuple) else (lang,))
        out.append(np.mean(p[mk] == (y[mk] if target is None else target)))
    return float(np.mean(out))


def lor(a, b):
    return float(np.log(a / (1 - a)) - np.log(b / (1 - b)))


LANGS6 = ["es", "pt", "cs", "sk", "da", "nb"]
SIS = {"es": "pt", "pt": "es", "cs": "sk", "sk": "cs", "da": "nb", "nb": "da"}
ALLM = ["NC", "NB", "LR-uni", "MLP-uni", "LR-uni-tfidf", "MC1", "LR-12", "MC2", "LR-ngram", "HMM"]
# recall of each language and windows assigned to the sister language (clean 50-character windows)
for mo in ALLM + ["HMM-chaineq", "HMM-32"]:
    for lang in LANGS6:
        v = rate("main", "len50", "len50", mo, lang)
        if v is not None:
            check(f"Crec@len50@{mo}@{lang}", 100 * v)
            check(f"Ctosis@len50@{mo}@{lang}", 400 * rate("main", "len50", "len50", mo, lang, SIS[lang]), tol=0.051)
# other treebanks: gains from order on three scales, error ratios, Czech windows sent to Slovak
for src, ins in (("pud", ("es", "pt", "cs")), ("gsd", ("es", "pt")), ("fictree", ("cs",))):
    acc_in = {mo: rate("xsource", "len50", "insrc", mo, ins) for mo in ALLM}
    acc_out = {mo: rate("xsource", "len50", src, mo) for mo in ALLM}
    for g, a, b in (("disc", "LR-ngram", "LR-uni-tfidf"), ("gen", "MC1", "NB"), ("gen3", "MC2", "NB")):
        for sc, f, tol in (("pts", lambda x, y: 100 * (x - y), 0.051), ("rer", lambda x, y: 100 * (1 - (1 - x) / (1 - y)), 0.51),
                           ("lor", lor, 0.0051)):
            gi, go = f(acc_in[a], acc_in[b]), f(acc_out[a], acc_out[b])
            check(f"Cxs@{src}@{g}@{sc}@in", gi, tol)
            check(f"Cxs@{src}@{g}@{sc}@out", go, tol)
            check(f"Cxs@{src}@{g}@{sc}@chg", go - gi, 2 * tol)
    for mo in ALLM:
        check(f"Cxe@{src}@{mo}@ratio", (1 - acc_out[mo]) / (1 - acc_in[mo]), 0.051)
    if src == "fictree":
        for mo in ("MC1", "MC2", "HMM"):
            check(f"Ccssk@fictree@{mo}@in", 100 * rate("xsource", "len50", "insrc", mo, "cs", "sk"))
            check(f"Ccssk@fictree@{mo}@out", 100 * rate("xsource", "len50", "fictree", mo, "cs", "sk"))
# the Czech/Slovak control, from the run file (recall columns), without the predictions
cpath = os.path.join(res, "results_runs_control.csv")
if os.path.exists(cpath):
    ctl = pd.read_csv(cpath)
    ctl = ctl[ctl.train_set != "check"]
    held = ctl[ctl.train_set == "held"].groupby(["test_set", "model"])[["recall_cs", "recall_sk"]].mean()
    work = ctl[ctl.train_set.str.startswith("work-")].groupby(["test_set", "model"]).recall_sk.mean()
    for mo in ALLM:
        for lang in ("cs", "sk"):
            check(f"Cctl@held@{mo}@{lang}@block@rec", 100 * held.loc[("held", mo), f"recall_{lang}"])
            check(f"Cctl@offctl@{mo}@{lang}@block@rec", 100 * held.loc[("official", mo), f"recall_{lang}"])
        check(f"Cctl@work@{mo}@sk@block@rec", 100 * work.loc[("work", mo)])
    G = {"gen2": ("MC1", "NB"), "disc2": ("LR-12", "LR-uni-tfidf"), "gen3": ("MC2", "NB"), "disc3": ("LR-ngram", "LR-uni-tfidf"),
         "para2": ("LR-12", "MC1"), "para3": ("LR-ngram", "MC2")}
    for g, (a, b) in G.items():
        for lang in ("cs", "sk"):
            col = f"recall_{lang}"
            off = (held.loc[("official", a), col], held.loc[("official", b), col])
            hel = (held.loc[("held", a), col], held.loc[("held", b), col])
            check(f"Ccs@held@{lang}@{g}@pts@off", 100 * (off[0] - off[1]))
            check(f"Ccs@held@{lang}@{g}@pts@ctl", 100 * (hel[0] - hel[1]))
            check(f"Ccs@held@{lang}@{g}@pts@chg", 100 * ((hel[0] - hel[1]) - (off[0] - off[1])), 0.11)
            check(f"Ccs@held@{lang}@{g}@lor@off", lor(*off), 0.0051)
            check(f"Ccs@held@{lang}@{g}@lor@ctl", lor(*hel), 0.0051)
        check(f"Ccs@work@sk@{g}@pts@ctl", 100 * (work.loc[("work", a)] - work.loc[("work", b)]))
    for mo in ALLM:
        check(f"Cce@held@sk@{mo}@ratio", (1 - held.loc[("official", mo), "recall_sk"]) / (1 - held.loc[("held", mo), "recall_sk"]), 0.051)
# paradigm with re-tuned models on clean windows: the largest difference
pr = [abs(A[("retuned", c, c, a)] - A[("retuned", c, c, b)]) for c in ("len20", "len50", "len100")
      for a, b in (("LR-uni-tfidf", "NB"), ("LR-12", "MC1"), ("LR-ngram", "MC2"))
      if ("retuned", c, c, a) in A and ("retuned", c, c, b) in A]
if len(pr) == 9:
    check("Cparamaxretuned", max(pr))
# HMM against the chains: the differences of the single seeds
S = {(r.setting, r.train_cond, r.test_set, r.model, r.seed): 100 * r.accuracy for r in allr.itertuples()}
for name, cond, a, b in (("hmm_mc1@len50", "len50", "HMM", "MC1"), ("hmm_mc1@len20", "len20", "HMM", "MC1"),
                         ("hmm_mc1@nodiac50", "nodiac50", "HMM", "MC1"), ("hmm32_mc1@nodiac50", "nodiac50", "HMM-32", "MC1"),
                         ("hmmchaineq_mc1@len50", "len50", "HMM-chaineq", "MC1"),
                         ("hmmchaineq_mc1@nodiac50", "nodiac50", "HMM-chaineq", "MC1")):
    ds = [S.get(("main", cond, cond, a, s), np.nan) - S.get(("main", cond, cond, b, s), np.nan) for s in range(3)]
    if not any(np.isnan(ds)):
        for nm, v in (("min", min(ds)), ("max", max(ds))):
            key = f"Cseed@{name}@{nm}"
            if key in macros:
                check(key, v)
# use of order by the HMMs: distance of the transition rows from the stationary distribution
hp = os.path.join(paper, "hmm_params") if os.path.isdir(os.path.join(paper, "hmm_params")) else os.path.join(wd, ".cache", "paperC", "hmm_params")
for cond in ("len50", "shuffle50"):
    vals = []
    for seed in range(3):
        f = os.path.join(hp, f"{cond}_S64_s{seed}.npz")
        if not os.path.exists(f):
            vals = []
            break
        z = np.load(f, allow_pickle=True)
        for i in range(6):
            T = z[f"A_{i}"]
            st = np.full(len(T), 1.0 / len(T))
            for _ in range(5000):  # stationary distribution by power iteration
                st = st @ T
            vals.append(float((st * 0.5 * np.abs(T - st[None, :]).sum(axis=1)).sum()))
    if vals:
        check(f"Chmmtv@{cond}", float(np.mean(vals)), 0.0051)

# ---------------------------------------------------------------- third revision
# other treebanks by language: gains from order on two relative scales, error factors, Czech windows sent to Slovak
SUB3 = {"pud-cs": ("pud", ("cs",)), "fictree-cs": ("fictree", ("cs",)), "pud-espt": ("pud", ("es", "pt")),
        "gsd-es": ("gsd", ("es",)), "gsd-pt": ("gsd", ("pt",))}
G3 = {"gen": ("MC1", "NB"), "gen3": ("MC2", "NB"), "hmm": ("HMM", "NB"), "disc2": ("LR-12", "LR-uni-tfidf"),
      "disc": ("LR-ngram", "LR-uni-tfidf")}
for sub, (src, langs) in SUB3.items():
    a_in = {mo: rate("xsource", "len50", "insrc", mo, langs) for mo in ALLM}
    a_out = {mo: rate("xsource", "len50", src, mo, langs) for mo in ALLM}
    if any(v is None for v in list(a_in.values()) + list(a_out.values())):
        fail(f"third revision: predictions missing for {sub}")
        continue
    for g, (a, b) in G3.items():
        for sc, f, tol in (("rer", lambda x, y: 100 * (1 - (1 - x) / (1 - y)), 0.51), ("lor", lor, 0.0051)):
            gi, go = f(a_in[a], a_in[b]), f(a_out[a], a_out[b])
            check(f"Cxl@{sub}@{g}@{sc}@in", gi, tol)
            check(f"Cxl@{sub}@{g}@{sc}@out", go, tol)
            check(f"Cxl@{sub}@{g}@{sc}@chg", go - gi, 2 * tol)
    for mo in ALLM:
        check(f"Cxf@{sub}@{mo}@ratio", (1 - a_out[mo]) / (1 - a_in[mo]), 0.051)
        if langs == ("cs",):
            s_in = 100 * rate("xsource", "len50", "insrc", mo, "cs", "sk")
            s_out = 100 * rate("xsource", "len50", src, mo, "cs", "sk")
            check(f"Ccs2sk@{sub}@{mo}@in", s_in)
            check(f"Ccs2sk@{sub}@{mo}@out", s_out)
            check(f"Ccs2sk@{sub}@{mo}@d", s_out - s_in, 0.11)
# the Czech/Slovak control at the level of the pair (mean of the two recalls), from the run file
if os.path.exists(cpath):
    pair = held[["recall_cs", "recall_sk"]].mean(axis=1)
    for mo in ALLM:
        check(f"Ccp@offctl@{mo}@acc", 100 * pair.loc[("official", mo)])
        check(f"Ccp@held@{mo}@acc", 100 * pair.loc[("held", mo)])
        check(f"Ccpf@{mo}@ratio", (1 - pair.loc[("official", mo)]) / (1 - pair.loc[("held", mo)]), 0.051)
        ref = [rate("main", "len50", "len50", mo, lang) for lang in ("cs", "sk")]
        if None not in ref:
            check(f"Ccp@offref@{mo}@acc", 100 * float(np.mean(ref)))
    G4 = dict(G, hmm=("HMM", "MC1"), hmmnb=("HMM", "NB"))
    for g, (a, b) in G4.items():
        off = (pair.loc[("official", a)], pair.loc[("official", b)])
        hel = (pair.loc[("held", a)], pair.loc[("held", b)])
        check(f"Ccpg@{g}@pts@off", 100 * (off[0] - off[1]))
        check(f"Ccpg@{g}@pts@held", 100 * (hel[0] - hel[1]))
        check(f"Ccpg@{g}@pts@chg", 100 * ((hel[0] - hel[1]) - (off[0] - off[1])), 0.11)
        check(f"Ccpg@{g}@lor@off", lor(*off), 0.0051)
        check(f"Ccpg@{g}@lor@held", lor(*hel), 0.0051)
        check(f"Ccpg@{g}@lor@chg", lor(*hel) - lor(*off), 0.0102)
    # Slovak recall of the HMM against naive Bayes on the official windows: control models and reference models
    check("Cb@ctl_hmmnb@official@sk@diff", 100 * (held.loc[("official", "HMM"), "recall_sk"] - held.loc[("official", "NB"), "recall_sk"]))
    v_h, v_n = rate("main", "len50", "len50", "HMM", "sk"), rate("main", "len50", "len50", "NB", "sk")
    if v_h is not None and v_n is not None:
        check("Cb@ctl_hmmnb@official-ref@sk@diff", 100 * (v_h - v_n))
    v_m = [rate("main", "len50", "len50", mo, lang) for mo in ("MC1", "NB") for lang in ("cs", "sk")]
    if None not in v_m:
        check("Cb@ctl_gen2@official-ref@pair@diff", 100 * (0.5 * (v_m[0] + v_m[1]) - 0.5 * (v_m[2] + v_m[3])))
    for mo in ALLM:
        check(f"Cce@work@sk@{mo}@ratio", (1 - work.loc[("official", mo)]) / (1 - work.loc[("work", mo)]), 0.051)
# the nearest-centroid baseline in the diacritic conditions
nc = {k: rate(*k, "NC") for k in (("main", "len50", "len50"), ("main", "nodiac50", "nodiac50"), ("lenctrl", "len50", "len50"),
                                   ("shift", "len50", "nodiac50"), ("mix", "mix50", "len50"), ("mix", "mix50", "nodiac50"))}
if None not in nc.values():
    check("Cb@diac_retrained@NC@diff", 100 * (nc[("main", "len50", "len50")] - nc[("main", "nodiac50", "nodiac50")]))
    check("Cb@diac_shift@NC@lor", lor(nc[("lenctrl", "len50", "len50")], nc[("shift", "len50", "nodiac50")]), 0.0051)
    check("Cb@diac_mix_vs_stripped@NC@diff", 100 * (nc[("main", "nodiac50", "nodiac50")] - nc[("mix", "mix50", "nodiac50")]))
    check("Cnc@mixcost", 100 * (nc[("lenctrl", "len50", "len50")] - nc[("mix", "mix50", "len50")]))
else:
    fail("third revision: predictions of the nearest-centroid baseline are missing")
# what the held-out units of the control are, and the EM iterations of the small HMMs of the tuning grid
dpath = os.path.join(res, "control_design.json")
if os.path.exists(dpath):
    cdz = json.load(open(dpath))
    check("Cctld@sk@sentsperdoc", cdz["held"]["sk"]["n_sents"] / cdz["held"]["sk"]["n_docs"])
    check("Cctld@cs@sentsperdoc", cdz["held"]["cs"]["n_sents"] / cdz["held"]["cs"]["n_docs"], 5.1)
    check("Cctlh@sk@orwell1984", cdz["held"]["sk"]["held_blocks_by_source"]["orwell1984"], 0.01)
    check("Cctlh@sk@rozpravky", cdz["held"]["sk"]["held_blocks_by_source"]["rozpravky"], 0.01)
tv3 = pd.read_csv(os.path.join(res, "tuning_clean50_val.csv"))
for _, r3 in tv3[tv3.model == "HMM"].iterrows():
    S3, it3 = json.loads(r3["config"])["n_states"], json.loads(r3["info"])["em_iters"]
    early3 = [i for i in it3 if i < 200]
    if early3 and f"Cemearly@{S3}@min" in macros:
        check(f"Cemearly@{S3}@min", min(early3), 0.01)
        check(f"Cemearly@{S3}@max", max(early3), 0.01)

# ---------------------------------------------------------------- fourth revision
# the two GSD treebanks together; one summary per test set; the decomposition of the errors of the order-aware models
# in points; the families of the Holm adjustment in the control; all from the saved predictions and the p-values
AW4, FR4c = ["MC1", "LR-12", "MC2", "LR-ngram", "HMM"], ["NB", "LR-uni", "LR-uni-tfidf", "MLP-uni"]
SUB4 = dict(SUB3)
SUB4["gsd-espt"] = ("gsd", ("es", "pt"))


def pair_share(setting, train, test, a, b, langs, kind):
    """Mean over seeds of the share of the windows of `langs` on which model b is right and model a is wrong
    (kind "override") or both are wrong (kind "both")."""
    out = []
    for seed in range(3):
        pa, pb = load_pred(setting, train, test, seed, a), load_pred(setting, train, test, seed, b)
        if pa is None or pb is None:
            return None
        (y, qa), (y2, qb) = pa, pb
        assert (y == y2).all()
        mk = np.isin(y, langs)
        wa, wb = qa[mk] != y[mk], qb[mk] != y[mk]
        out.append(np.mean(wa & ~wb) if kind == "override" else np.mean(wa & wb))
    return float(np.mean(out))


def gmean(xs):
    return float(np.exp(np.mean(np.log(xs))))


for sub, (src, langs) in SUB4.items():
    a_in = {mo: rate("xsource", "len50", "insrc", mo, langs) for mo in ALLM}
    a_out = {mo: rate("xsource", "len50", src, mo, langs) for mo in ALLM}
    if any(v is None for v in list(a_in.values()) + list(a_out.values())):
        fail(f"fourth revision: predictions missing for {sub}")
        continue
    if sub == "gsd-espt":
        for g, (a, b) in G3.items():
            for sc, f, tol in (("rer", lambda x, y: 100 * (1 - (1 - x) / (1 - y)), 0.51), ("lor", lor, 0.0051)):
                gi, go = f(a_in[a], a_in[b]), f(a_out[a], a_out[b])
                check(f"Cxl@{sub}@{g}@{sc}@in", gi, tol)
                check(f"Cxl@{sub}@{g}@{sc}@out", go, tol)
                check(f"Cxl@{sub}@{g}@{sc}@chg", go - gi, 2 * tol)
        for mo in ALLM:
            check(f"Cxf@{sub}@{mo}@ratio", (1 - a_out[mo]) / (1 - a_in[mo]), 0.051)
    check(f"Cxm@{sub}@mlor@v", float(np.mean([lor(a_out[a], a_out[b]) - lor(a_in[a], a_in[b]) for a, b in G3.values()])), 0.0051)
    fac = {mo: (1 - a_out[mo]) / (1 - a_in[mo]) for mo in AW4 + FR4c}
    check(f"Cxm@{sub}@efr@ref", gmean([fac[mo] for mo in FR4c]), 0.0051)
    check(f"Cxm@{sub}@efr@oth", gmean([fac[mo] for mo in AW4]), 0.0051)
    check(f"Cxm@{sub}@efr@v", gmean([fac[mo] for mo in AW4]) / gmean([fac[mo] for mo in FR4c]), 0.0051)
    for kind, tag in (("override", "ovr"), ("both", "both")):
        s_in = 100 * float(np.mean([pair_share("xsource", "len50", "insrc", a, b, langs, kind) for a, b in G3.values()]))
        s_out = 100 * float(np.mean([pair_share("xsource", "len50", src, a, b, langs, kind) for a, b in G3.values()]))
        check(f"Cxm@{sub}@{tag}@ref", s_in, 0.0051)
        check(f"Cxm@{sub}@{tag}@oth", s_out, 0.0051)
        check(f"Cxm@{sub}@{tag}@v", s_out - s_in, 0.0102)
        if kind == "override":
            ov_d = s_out - s_in
        else:
            check(f"Cxm@{sub}@ovrshare", 100 * ov_d / (ov_d + s_out - s_in), 0.51)
    for fname, mods in (("free", FR4c), ("aware", AW4)):
        loss = [100 * (a_in[mo] - a_out[mo]) for mo in mods]
        check(f"Cxloss@{sub}@{fname}@min", min(loss))
        check(f"Cxloss@{sub}@{fname}@max", max(loss))
    if langs == ("cs",):
        add = {}
        for mo in AW4:
            d_sk = rate("xsource", "len50", src, mo, "cs", "sk") - rate("xsource", "len50", "insrc", mo, "cs", "sk")
            add[mo] = 100 * d_sk / (a_in[mo] - a_out[mo])
            check(f"Caddsk@{sub}@{mo}", add[mo], 0.51)
        for fname, mods in (("gen", ["MC1", "MC2", "HMM"]), ("disc", ["LR-12", "LR-ngram"]), ("aware", AW4)):
            check(f"Caddsk@{sub}@{fname}@min", min(add[mo] for mo in mods), 0.51)
            check(f"Caddsk@{sub}@{fname}@max", max(add[mo] for mo in mods), 0.51)
for mo in ("MC1", "HMM"):
    check(f"Ccs2sk2@fictree-cs@{mo}", 100 * rate("xsource", "len50", "fictree", mo, "cs", "sk"), 0.0051)
# the control at the level of the pair: summary, losses in points and the Czech error factors
if os.path.exists(cpath):
    pair4 = held[["recall_cs", "recall_sk"]].mean(axis=1)
    C5 = {"gen2": ("MC1", "NB"), "gen3": ("MC2", "NB"), "hmmnb": ("HMM", "NB"), "disc2": ("LR-12", "LR-uni-tfidf"), "disc3": ("LR-ngram", "LR-uni-tfidf")}
    check("Cxm@control-pair@mlor@v", float(np.mean([lor(pair4.loc[("official", a)], pair4.loc[("official", b)]) - lor(pair4.loc[("held", a)], pair4.loc[("held", b)])
                                                    for a, b in C5.values()])), 0.0051)
    facp = {mo: (1 - pair4.loc[("official", mo)]) / (1 - pair4.loc[("held", mo)]) for mo in AW4 + FR4c}
    check("Cxm@control-pair@efr@v", gmean([facp[mo] for mo in AW4]) / gmean([facp[mo] for mo in FR4c]), 0.0051)
    check("Cxm@control-pair@efr@ref", gmean([facp[mo] for mo in FR4c]), 0.0051)
    check("Cxm@control-pair@efr@oth", gmean([facp[mo] for mo in AW4]), 0.0051)
    for kind, tag in (("override", "ovr"), ("both", "both")):
        sh = {t: 100 * float(np.mean([0.5 * (pair_share("control", "held", t, a, b, ("cs",), kind) + pair_share("control", "held", t, a, b, ("sk",), kind))
                                      for a, b in C5.values()])) for t in ("held", "official")}
        check(f"Cxm@control-pair@{tag}@ref", sh["held"], 0.0051)
        check(f"Cxm@control-pair@{tag}@oth", sh["official"], 0.0051)
        check(f"Cxm@control-pair@{tag}@v", sh["official"] - sh["held"], 0.0102)
    for fname, mods in (("free", FR4c), ("aware", AW4)):
        loss = [100 * (pair4.loc[("held", mo)] - pair4.loc[("official", mo)]) for mo in mods]
        check(f"Ccploss@{fname}@min", min(loss))
        check(f"Ccploss@{fname}@max", max(loss))
        czf = [(1 - held.loc[("official", mo), "recall_cs"]) / (1 - held.loc[("held", mo), "recall_cs"]) for mo in mods]
        check(f"Ccecs@{fname}@min", min(czf), 0.051)
        check(f"Ccecs@{fname}@max", max(czf), 0.051)
    for g_, (a, b) in (("para2", ("LR-12", "MC1")), ("para3", ("LR-ngram", "MC2"))):
        check(f"Cb@ctl_{g_}@official@pair@diff", 100 * (pair4.loc[("official", a)] - pair4.loc[("official", b)]))
        check(f"Cb@ctl_{g_}@held@pair@block@diff", 100 * (pair4.loc[("held", a)] - pair4.loc[("held", b)]))
        refp = [0.5 * (rate("main", "len50", "len50", mo, "cs") + rate("main", "len50", "len50", mo, "sk")) for mo in (a, b)]
        check(f"Cb@ctl_{g_}@official-ref@pair@diff", 100 * (refp[0] - refp[1]))
    hn = [0.5 * (rate("main", "len50", "len50", mo, "cs") + rate("main", "len50", "len50", mo, "sk")) for mo in ("HMM", "NB")]
    check("Cb@ctl_hmmnb@official-ref@pair@diff", 100 * (hn[0] - hn[1]))
    check("Cb@ctl_gen2@official-ref@sk@diff", 100 * (rate("main", "len50", "len50", "MC1", "sk") - rate("main", "len50", "len50", "NB", "sk")))
    check("Cctlw@off@NB@sk", 100 * work.loc[("official", "NB")])


# Holm adjustment of the four pair-level changes within four families, from the bootstrap p-values of the result files
def holm4(p):
    p = np.asarray(p, dtype=float)
    out, run = np.empty(len(p)), 0.0
    for i_, ix_ in enumerate(np.argsort(p, kind="stable")):
        run = max(run, min(1.0, (len(p) - i_) * p[ix_]))
        out[ix_] = run
    return out


cg4 = pd.read_csv(os.path.join(res, "control_pair_gains.csv"))
cs4 = pd.read_csv(os.path.join(res, "control_scales.csv"))
O4c, P4c = ["gen2", "disc2", "gen3", "disc3"], ["para2", "para3"]
p_pair = cg4[(cg4.scale == "lor") & cg4.contrast.isin(O4c)].set_index("contrast").p_boot.reindex(O4c)
p_pairp = cg4[(cg4.scale == "lor") & cg4.contrast.isin(P4c)].p_boot.to_numpy()
p_lang = cs4[(cs4.test_set == "held") & (cs4.scale == "lor") & cs4.contrast.isin(O4c)].p_boot.to_numpy()
p_langp = cs4[(cs4.test_set == "held") & (cs4.scale == "lor") & cs4.contrast.isin(P4c)].p_boot.to_numpy()
for famn, extra in (("pair4", []), ("pair6", [p_pairp]), ("order12", [p_lang]), ("table18", [p_pairp, p_lang, p_langp])):
    adj = holm4(np.concatenate([p_pair.to_numpy()] + extra))[:4]
    if macros.get(f"Cctlfam@{famn}@n") != str(4 + sum(len(e_) for e_ in extra)):
        fail(f"    MISMATCH Cctlfam@{famn}@n: macro {macros.get(f'Cctlfam@{famn}@n')}")
    for g_, v_ in zip(O4c, adj):
        want = "<0.001" if v_ < 0.0005 else f"={v_:.3f}"
        if macros.get(f"Cctlfam@{famn}@{g_}@ph") != want:
            fail(f"    MISMATCH Cctlfam@{famn}@{g_}@ph: macro {macros.get(f'Cctlfam@{famn}@{g_}@ph')} vs recomputed {want}")
xl4 = pd.read_csv(os.path.join(res, "xsource_by_language.csv"))
xl4 = xl4[(xl4.unit == "block") & (xl4.scale == "lor")]
want = "<0.001" if holm4(xl4.p_boot.to_numpy()).min() < 0.0005 else f"={holm4(xl4.p_boot.to_numpy()).min():.3f}"
if macros.get("Cxlholm@minp") != want or macros.get("Cxlholm@n") != str(len(xl4)):
    fail(f"    MISMATCH Cxlholm: macros {macros.get('Cxlholm@minp')}, {macros.get('Cxlholm@n')} vs recomputed {want}, {len(xl4)}")
# the held-out Slovak blocks of the first control that are passages of the four prose works
if os.path.exists(dpath):
    hb4 = cdz["held"]["sk"]["held_blocks_by_source"]
    check("Cctlh@sk@fourworks", sum(hb4[w_] for w_ in cdz["works"]), 0.01)
# the Czech windows of FicTree by work (from the result file; the works are those of the treebank's sentence identifiers)
fw4 = pd.read_csv(os.path.join(res, "fictree_by_work.csv"))
fw4 = fw4[fw4.model.isin(AW4)]
top4 = fw4.groupby("work").to_slovak.max().idxmax()
check("Cfw@top@windows", fw4[fw4.work == top4].windows.iloc[0], 0.01)
check("Cfw@top@min", fw4[fw4.work == top4].to_slovak.min(), 0.51)
check("Cfw@top@max", fw4[fw4.work == top4].to_slovak.max(), 0.51)
check("Cfw@rest@min", fw4[fw4.work != top4].to_slovak.min(), 0.51)
check("Cfw@rest@max", fw4[fw4.work != top4].to_slovak.max(), 0.51)
ins4 = [100 * rate("xsource", "len50", "insrc", mo, "cs", "sk") for mo in AW4]
check("Cfw@insrc@min", min(ins4))
check("Cfw@insrc@max", max(ins4))

# ---------------------------------------------------------------- fifth revision
# (a) Holm adjustment of the four pair-level changes with documents as units on the held-out side
cd5 = pd.read_csv(os.path.join(res, "control_pair_docs.csv")).set_index(["quantity", "name"])
adj5 = holm4([cd5.loc[("change of the log-odds difference", g_), "p_boot"] for g_ in O4c])
for g_, v_ in zip(O4c, adj5):
    want = "<0.001" if v_ < 0.0005 else f"={v_:.3f}"
    if macros.get(f"Ccpd@chg@{g_}@ph") != want:
        fail(f"    MISMATCH Ccpd@chg@{g_}@ph: macro {macros.get(f'Ccpd@chg@{g_}@ph')} vs recomputed {want}")
# (b) the Monte-Carlo check, from its result file: the Holm adjustment per generator is recomputed from the pooled row's
#     definition where possible, and the summaries of the text are recomputed from the rows
mc5 = pd.read_csv(os.path.join(res, "mc_error.csv"), dtype={"generator": str}).set_index("generator")
g5 = mc5.drop(index=["article", "pooled"])
if macros.get("Cmc@G") != str(len(g5)):
    fail(f"    MISMATCH Cmc@G: macro {macros.get('Cmc@G')} vs {len(g5)}")
if macros.get("Cmc@R", "").replace("{,}", "") != str(int(mc5.loc["pooled", "replicates"])):
    fail(f"    MISMATCH Cmc@R: macro {macros.get('Cmc@R')} vs {int(mc5.loc['pooled', 'replicates'])}")
for g_ in O4c:
    c_ = f"p_holm_{g_}"
    for tag_, v_ in (("min", f"{g5[c_].min():.3f}"), ("max", f"{g5[c_].max():.3f}"), ("nabove", str(int((g5[c_] >= 0.05).sum()))),
                     ("pooled", "<0.001" if mc5.loc["pooled", c_] < 0.0005 else f"={mc5.loc['pooled', c_]:.3f}")):
        if macros.get(f"Cmc@pair4@{g_}@{tag_}") != v_:
            fail(f"    MISMATCH Cmc@pair4@{g_}@{tag_}: macro {macros.get(f'Cmc@pair4@{g_}@{tag_}')} vs recomputed {v_}")
    # the row of the article repeats the adjusted values of control_holm_families.csv (family of four)
    hf5 = pd.read_csv(os.path.join(res, "control_holm_families.csv"))
    ref5 = hf5[(hf5.family == "pair4") & (hf5.contrast == g_)].p_holm.iloc[0]
    if abs(mc5.loc["article", c_] - ref5) > 1e-12:
        fail(f"    MISMATCH mc_error.csv article row {c_}: {mc5.loc['article', c_]} vs control_holm_families.csv {ref5}")
check("Cmc@hmmpud@hi@min", g5.hmm_pud_cs_hi.min(), 0.00051)
check("Cmc@hmmpud@hi@max", g5.hmm_pud_cs_hi.max(), 0.00051)
check("Cmc@hmmpud@hi@pooled", mc5.loc["pooled", "hmm_pud_cs_hi"], 0.00051)
if macros.get("Cmc@hmmpud@nexcl") != str(int((g5.hmm_pud_cs_hi < 0).sum())):
    fail(f"    MISMATCH Cmc@hmmpud@nexcl: macro {macros.get('Cmc@hmmpud@nexcl')} vs {int((g5.hmm_pud_cs_hi < 0).sum())}")
xh5 = xl4[(xl4.subset == "pud-cs") & (xl4.contrast == "hmm")].iloc[0]
if abs(mc5.loc["article", "hmm_pud_cs_hi"] - xh5.ci95_hi) > 1e-9:
    fail(f"    MISMATCH mc_error.csv article row hmm_pud_cs_hi: {mc5.loc['article', 'hmm_pud_cs_hi']} vs xsource_by_language.csv {xh5.ci95_hi}")
# (c) the units of the document-level check of the control: the Czech documents are counted from the saved predictions;
#     for Slovak the windows of a seed do not use every held-out block, so the predictions give a lower bound and the
#     number of held-out texts an upper bound
try:
    docs5 = {"cs": set(), "sk": set()}
    for seed in (0, 1, 2):
        z5 = np.load(os.path.join(pred_dir("preds_rev"), f"control__held__held__s{seed}__NB.npz"))
        for lang in docs5:
            docs5[lang] |= set(z5["docs"][z5["y"] == lang].tolist())
    if macros.get("Cndocs@ctrl-held@cs") != str(len(docs5["cs"])):
        fail(f"    MISMATCH Cndocs@ctrl-held@cs: macro {macros.get('Cndocs@ctrl-held@cs')} vs {len(docs5['cs'])} documents in the predictions")
    n5 = int(macros.get("Cndocs@ctrl-held@sk", "0"))
    if not (len(docs5["sk"]) <= n5 <= int(macros.get("Cctld@sk@helddocs", "0"))):
        fail(f"    MISMATCH Cndocs@ctrl-held@sk: macro {n5} outside [{len(docs5['sk'])} texts in the predictions, {macros.get('Cctld@sk@helddocs')} held-out texts]")
    n_checked += 2
except FileNotFoundError:
    fail("fifth revision: predictions of the control are missing")
