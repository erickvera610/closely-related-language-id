"""Macros and tables of the revised Paper C (first and second revision), from the result files.

Every number in the revised manuscript comes from manuscript/results_macros.tex,
which this script writes. Accuracy, macro-F1, per-language F1, the share of
errors that stay within a language pair and within-pair accuracy are computed
here from the saved per-window predictions, so that every run is scored by the
same code:
  * first-submission runs of NC, NB, LR-uni, MLP-uni, MC1 and LR-ngram
    (.cache/paperC/preds; their accuracies equal results_runs.csv)
  * every run added in the revision (.cache/paperC/preds_rev), including the
    retrained HMMs with the emission floor selected on validation data and the
    OpenLID-v3 reference.
The HMM runs of the first submission (floor 1e-3) are replaced by the retrained
models with the selected floor; the reproduction of the old predictions is
reported in results/hmm_eps.csv.
Display names: LR-uni-tfidf -> LR-1, LR-12 -> LR-12, LR-ngram -> LR-123.
Writes manuscript/results_macros.tex, manuscript/table_*.tex and
results/summary_revision.csv.
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

CODE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_C_DIR"], "code")
sys.path.insert(0, CODE)
import lid_data as LD  # noqa: E402

W = os.environ["CS_WORKDIR"]
C_RES = os.path.join(os.path.dirname(CODE), "results")
C_MS = os.path.join(os.path.dirname(CODE), "manuscript")
P_OLD = os.path.join(W, ".cache", "paperC", "preds")
P_REV = os.path.join(W, ".cache", "paperC", "preds_rev")
T_START = time.time()
SEEDS = [0, 1, 2]
CONDS = ["len20", "len50", "len100", "nodiac50", "translit50", "shuffle50"]
FREE = ["NC", "NB", "LR-uni", "MLP-uni", "LR-uni-tfidf"]
AWARE = ["MC1", "LR-12", "MC2", "LR-ngram", "HMM"]
OL = ["OL-closed", "OL-open"]
MODELS = FREE + AWARE
SHOW = {"NC": "Nearest centroid", "NB": "Naive Bayes", "LR-uni": "LR-uni", "MLP-uni": "MLP-uni",
        "LR-uni-tfidf": "LR-1", "MC1": "MC1", "LR-12": "LR-12", "MC2": "MC2", "LR-ngram": "LR-123",
        "HMM": "HMM (64 states)", "OL-closed": "OpenLID-v3, six labels", "OL-open": "OpenLID-v3, all labels"}
SISTER = {a: b for p in LD.PAIRS for a, b in (p, p[::-1])}
NAMES = {"es": "Spanish", "pt": "Portuguese", "cs": "Czech", "sk": "Slovak", "da": "Danish", "nb": "Norwegian Bokm{\\aa}l"}
PAIRS = ["-".join(p) for p in LD.PAIRS]


def metrics(y, pred):
    y, pred = np.asarray(y).astype(str), np.asarray(pred).astype(str)
    out = {"accuracy": float(np.mean(pred == y)), "n": len(y)}
    langs = [l for l in LD.LANGS if l in set(y)]
    for lang in langs:
        tp = np.sum((pred == lang) & (y == lang))
        fp = np.sum((pred == lang) & (y != lang))
        fn = np.sum((pred != lang) & (y == lang))
        out[f"f1_{lang}"] = 2 * tp / max(2 * tp + fp + fn, 1)
    out["macro_f1"] = float(np.mean([out[f"f1_{l}"] for l in langs]))
    err = pred != y
    out["wp_share"] = float(np.mean([SISTER.get(t) == p for t, p in zip(y[err], pred[err])])) if err.any() else np.nan
    for a, b in LD.PAIRS:
        mk = (y == a) | (y == b)
        if mk.any():
            out[f"pair_{a}-{b}"] = float(np.mean(pred[mk] == y[mk]))
    return out


# ------------------------------------------------------------------ collect every run from its predictions
rows = []
for f in glob.glob(os.path.join(P_OLD, "pred_*.npz")):
    cond, s, model = os.path.basename(f)[5:-4].split("_", 2)
    if model == "HMM" or (model == "LR-ngram" and cond == "shuffle50"):
        continue  # superseded: HMM with the selected floor; LR-ngram on shuffled windows with the exact analyzer
    z = np.load(f)
    rows.append({"setting": "main", "train_cond": cond, "test_set": cond, "seed": int(s[1:]), "model": model,
                 **metrics(z["y"], z["pred"])})
for f in glob.glob(os.path.join(P_REV, "*.npz")):
    setting, train_cond, test_set, s, model = os.path.basename(f)[:-4].split("__")
    if setting == "control":
        continue  # Czech/Slovak control: summarised from results/control_summary.csv
    z = np.load(f)
    if setting == "openlid":
        setting, train_cond = "main", test_set
    rows.append({"setting": setting, "train_cond": train_cond, "test_set": test_set, "seed": int(s[1:]),
                 "model": model, **metrics(z["y"], z["pred"])})
    if setting == "xsource" and test_set == "insrc":
        y_, p_ = z["y"].astype(str), z["pred"].astype(str)
        for sub_, langs_ in (("insrc-espt", ("es", "pt")), ("insrc-cs", ("cs",))):
            mk_ = np.isin(y_, langs_)
            rows.append({"setting": setting, "train_cond": train_cond, "test_set": sub_, "seed": int(s[1:]),
                         "model": model, **metrics(y_[mk_], p_[mk_])})
runs = pd.DataFrame(rows)
assert not runs.duplicated(["setting", "train_cond", "test_set", "seed", "model"]).any()
# consistency with the first-submission result files (accuracy of the reused runs)
old = pd.read_csv(os.path.join(C_RES, "results_runs.csv"))
old = old[old.model.isin(["NC", "NB", "LR-uni", "MLP-uni", "MC1", "LR-ngram"])
          & ~((old.model == "LR-ngram") & (old.condition == "shuffle50"))]
chk = runs[runs.setting == "main"].merge(old, left_on=["train_cond", "seed", "model"],
                                         right_on=["condition", "seed", "model"], suffixes=("", "_old"))
assert len(chk) == len(old) and float((chk.accuracy - chk.accuracy_old).abs().max()) < 1e-9
print("reused first-submission runs:", len(chk), "| max |accuracy difference|:",
      float((chk.accuracy - chk.accuracy_old).abs().max()))
summ = (runs.groupby(["setting", "train_cond", "test_set", "model"])
        .agg(acc=("accuracy", "mean"), sd=("accuracy", "std"), mf1=("macro_f1", "mean"), wp=("wp_share", "mean"),
             n_seeds=("seed", "nunique"), **{f"f1_{l}": (f"f1_{l}", "mean") for l in LD.LANGS},
             **{f"pair_{p}": (f"pair_{p}", "mean") for p in PAIRS})
        .reset_index())
summ.to_csv(os.path.join(C_RES, "summary_revision.csv"), index=False)

# ------------------------------------------------------------------ macros
mac = []


def m(name, value):
    mac.append("\\expandafter\\def\\csname %s\\endcsname{%s}" % (name, value))


def pct(x):
    return f"{100 * x:.1f}"


def nb(x, d=1):
    """An interval bound for a table: a minus sign in math mode, and more decimals when a bound
    that is not zero would print as zero, so that the reader can see on which side of zero it lies."""
    for dd in (d, d + 1, d + 2):
        v = round(float(x), dd) + 0.0
        t = f"{v:.{dd}f}"
        if v != 0 or float(x) == 0:
            break
    return "$-$" + t[1:] if t.startswith("-") else t


def get(setting, train, test, model, col="acc"):
    r = summ[(summ.setting == setting) & (summ.train_cond == train) & (summ.test_set == test) & (summ.model == model)]
    return r[col].iloc[0] if len(r) and r.n_seeds.iloc[0] == 3 else np.nan


PREFIX = {"main": "C", "retuned": "Cr", "lenctrl": "Clc", "shift": "Csh", "mix": "Cmix", "xsource": "Cxs"}
for _, r in summ.iterrows():
    if r.n_seeds < 3 or r.setting not in PREFIX:
        continue
    p = PREFIX[r.setting]
    key = r.test_set if r.setting in ("main", "retuned", "lenctrl", "shift", "mix", "xsource") else r.train_cond
    m(f"{p}acc@{key}@{r.model}", pct(r.acc))
    m(f"{p}sd@{key}@{r.model}", pct(r.sd))
    m(f"{p}mf@{key}@{r.model}", pct(r.mf1))
    if pd.notna(r.wp):
        m(f"{p}wp@{key}@{r.model}", f"{100 * r.wp:.0f}")
    for pr in PAIRS:
        if pd.notna(r[f"pair_{pr}"]):
            m(f"{p}pair@{key}@{r.model}@{pr}", pct(r[f"pair_{pr}"]))
# family ranges (learned models) and the best retrained model per condition
for c in CONDS:
    acc = {mo: get("main", c, c, mo) for mo in MODELS}
    learned = {k: v for k, v in acc.items() if k != "NC" and pd.notna(v)}
    if learned:
        best = max(learned, key=learned.get)
        m(f"Cbest@{c}", SHOW[best])
        m(f"Cbestacc@{c}", pct(learned[best]))
        m(f"Cerrbest@{c}", pct(1 - learned[best]))
# gain from 20 to 50 characters (retrained setting)
for mo in MODELS + OL:
    a20, a50 = get("main", "len20", "len20", mo), get("main", "len50", "len50", mo)
    if pd.notna(a20) and pd.notna(a50):
        m(f"Cgainlen@{mo}", pct(a50 - a20))
# data and protocol constants
m("Cntrain", f"{LD.N_PER_LANG['train']:,}".replace(",", "{,}"))
m("Cnval", f"{LD.N_PER_LANG['val']:,}".replace(",", "{,}"))
m("Cntest", f"{LD.N_PER_LANG['test']:,}".replace(",", "{,}"))
m("Cntestall", f"{6 * LD.N_PER_LANG['test']:,}".replace(",", "{,}"))

# ------------------------------------------------------------------ bootstrap contrasts and data descriptions
for ex_name in ("extra_macros_rev.json", "extra_macros_data.json", "extra_macros_splits.json"):
    ex_path = os.path.join(C_RES, ex_name)
    if os.path.exists(ex_path):
        for k, v in json.load(open(ex_path)).items():
            m(k, v)

# ------------------------------------------------------------------ HMM: emission floor, capacity, convergence
eps_path = os.path.join(C_RES, "hmm_eps.csv")
sel_path = os.path.join(C_RES, "hmm_eps_selected.json")
hmm_tab = None
PARTIAL = []
if os.path.exists(eps_path) and os.path.exists(sel_path):
    he = pd.read_csv(eps_path)
    sel = json.load(open(sel_path))
    best_eps = sel["eps"]
    m("Chmmeps", f"10^{{{int(round(np.log10(best_eps)))}}}")
    for e, v in sel["val_acc"].items():
        m(f"Chmmval@{int(round(np.log10(float(e))))}", pct(v))
    for cond, e in sel.get("eps_retuned", {}).items():
        m(f"Chmmepsr@{cond}", f"10^{{{int(round(np.log10(e)))}}}")
    g = he[he.split.isin(["val", "test"])].groupby(["model", "eps", "split"]).accuracy.agg(["mean", "count", "std"]).reset_index()
    hmm_tab = g
    for _, r in g.iterrows():
        tag = r.model.replace("@", "-")
        e10 = int(round(np.log10(r.eps)))
        m(f"Chmm@{tag}@{e10}@{r.split}", pct(r["mean"]))
        if e10 == int(round(np.log10(best_eps))):
            m(f"Chmmsel@{tag}@{r.split}", pct(r["mean"]))  # with the selected floor
            m(f"Chmmselsd@{tag}@{r.split}", pct(r["std"]) if pd.notna(r["std"]) else "n/a")
        if e10 == -3:
            m(f"Chmmold@{tag}@{r.split}", pct(r["mean"]))  # with the first-version floor
    # validation accuracy of seed 0 by number of states (the windows on which the number of states was chosen)
    for tag_ in ("HMM-32", "HMM", "HMM-128"):
        for e_, nm_ in ((1e-3, "old"), (best_eps, "sel")):
            v_ = he[(he.model == tag_) & (he.seed == 0) & (he.split == "val") & np.isclose(he.eps, e_)].accuracy
            if len(v_):
                m(f"Chmmv0@{tag_}@{nm_}", pct(v_.iloc[0]))
    # EM iterations: every randomly initialised model and every chain-initialised model of the equal-iteration runs
    # ran 200 iterations for each language (the article says so)
    _it = he[he.em_iters.notna() & he.model.str.replace("@nodiac50", "").isin(["HMM-32", "HMM", "HMM-128", "HMM-chaineq"])]
    _bad = _it[~_it.em_iters.isin(["200|200|200|200|200|200"])]
    assert not len(_bad), _bad[["model", "seed", "em_iters"]].drop_duplicates()
    # all training runs: only the one-state models and the first chain-initialised runs stopped before the cap
    _lg = pd.read_csv(os.path.join(C_RES, "hmm_revision_log.csv"))
    _early = _lg[~_lg.em_iters.isin(["200|200|200|200|200|200", "400|400|400|400|400|400", "600|600|600|600|600|600"])]
    assert _early.tag.str.match(r"^(chain50|chainnd50)_|^[a-z0-9]+_S1_").all(), _early.tag.tolist()
    assert (_lg[_lg.n_states == 1].em_iters.str.split("|").apply(lambda v_: max(map(int, v_))) <= 5).all()
    _ctl_path = os.path.join(C_RES, "results_runs_control.csv")
    if os.path.exists(_ctl_path):
        _ci = pd.read_csv(_ctl_path)
        _ci = _ci[(_ci.model == "HMM") & (_ci.train_set != "check")].em_iters.dropna().astype(str)
        assert _ci.str.split("|").apply(lambda v_: set(v_) == {"200"}).all(), _ci.unique()
    _ch = he[he.model.isin(["HMM-chain", "HMM-chain@nodiac50"]) & he.em_iters.notna()]
    m("Chmmchainminiters", str(min(int(x_) for v_ in _ch.em_iters for x_ in v_.split("|"))) if len(_ch) else "n/a")
    # convergence: change of test accuracy after 400 and 600 EM iterations (three seeds, selected floor)
    b0 = he[(he.model == "HMM") & (he.split == "test")].set_index(["seed", "eps"]).accuracy
    c0 = he[he.model.str.startswith("HMM-it") & (he.split == "test") & np.isclose(he.eps, best_eps)]
    if len(c0):
        d0 = c0.assign(d=[r.accuracy - b0.get((r.seed, r.eps), np.nan) for r in c0.itertuples()])
        m("Chmmconvmax", pct(d0.d.abs().max()))  # largest change in a single seed
        m("Chmmconvseeds", str(int(d0.groupby("model").seed.nunique().min())))
        for it_, gg in d0.groupby("model"):
            v_ = round(100 * gg.d.mean(), 1) + 0.0
            m(f"Chmmconvmean@{it_.replace('HMM-it', '')}", f"{v_:.1f}".replace("-", "$-$"))
            m(f"Chmmconvacc@{it_.replace('HMM-it', '')}", pct(gg.accuracy.mean()))
# training cost: CPU seconds per run with one thread
log_path = os.path.join(C_RES, "hmm_revision_log.csv")
if os.path.exists(log_path):
    lg = pd.read_csv(log_path)
    for (cond, s), gg in lg[~lg.tag.str.contains("_it")].groupby(["cond", "n_states"]):
        m(f"Chmmcpu@{cond}@{s}", f"{gg.cpu_seconds.mean():.0f}")
    it = lg[lg.tag.str.contains("_it")]
    for _, r in it.iterrows():
        m(f"Chmmiters@{r.tag.split('_it')[-1]}", r.em_iters.split("|")[0])
    capped = lg[(lg.n_states == 64) & ~lg.tag.str.contains("_it")]
    if len(capped):
        allit = [int(x) for e in capped.em_iters for x in e.split("|")]
        m("Chmmcapshare", f"{100 * np.mean(np.array(allit) >= 200):.0f}")
tim_path = os.path.join(C_RES, "timing.csv")
if os.path.exists(tim_path):
    tm = pd.read_csv(tim_path)
    for _, r in tm.iterrows():
        v = r.cpu_seconds
        m(f"Ccpu@{r.model}", f"{v:.0f}" if v >= 10 else (f"{v:.1f}" if v >= 0.1 else f"{v:.2f}"))

# ------------------------------------------------------------------ OpenLID-v3: where the all-labels errors go
oe_path = os.path.join(C_RES, "openlid_v3_open_errors.csv")
if os.path.exists(oe_path):
    oe = pd.read_csv(oe_path)
    inv = {"spa_Latn": "es", "por_Latn": "pt", "ces_Latn": "cs", "slk_Latn": "sk", "dan_Latn": "da", "nob_Latn": "nb"}
    oe["dest"] = oe.predicted_label.map(lambda x: inv.get(x, x))
    for cond in ["len20", "len50", "nodiac50"]:
        sub = oe[oe.condition == cond]
        tot = sub.n.sum()
        out6 = sub[~sub.dest.isin(LD.LANGS)]
        m(f"Colout@{cond}", f"{100 * out6.n.sum() / tot:.0f}")  # share of errors that leave the six labels
        nb_nn = sub[(sub["true"] == "nb") & (sub.predicted_label == "nno_Latn")].n.sum()
        nb_all = sub[sub["true"] == "nb"].n.sum()
        if nb_all:
            m(f"Colnbnn@{cond}", f"{100 * nb_nn / nb_all:.0f}")  # share of Bokmaal errors that go to Nynorsk
    top = (oe[oe.condition == "len50"].groupby(["true", "predicted_label"]).n.sum().reset_index()
           .sort_values("n", ascending=False))
    lines = ["\\begin{tabular}{@{}llrr@{}}", "\\toprule",
             "True language & Predicted label & Windows & Share of the language's errors (\\%) \\\\", "\\midrule"]
    tot_by = oe[oe.condition == "len50"].groupby("true").n.sum()
    for _, r in top.head(12).iterrows():
        lines.append(f"{NAMES[r['true']]} & \\texttt{{{r.predicted_label.replace('_', chr(92) + '_')}}} & "
                     f"{r.n / 3:.1f} & {100 * r.n / tot_by[r['true']]:.0f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(C_MS, "table_openlid_errors.tex"), "w").write("\n".join(lines) + "\n")

# ------------------------------------------------------------------ tables
def cell(setting, train, test, model, sd=True):
    a, s = get(setting, train, test, model), get(setting, train, test, model, "sd")
    if pd.isna(a):
        return "n/a"
    return f"{100 * a:.1f}" + (f" $\\pm$ {100 * s:.1f}" if sd else "")


GROUPS = [("Character unigrams (order-free)", ["NC", "NB", "LR-uni", "MLP-uni", "LR-uni-tfidf"]),
          ("Character bigrams", ["MC1", "LR-12"]), ("Character trigrams", ["MC2", "LR-ngram"]),
          ("Latent order", ["HMM"]), ("Off-the-shelf, not retrained", OL)]
PAR = {"NC": "baseline", "NB": "gen.", "LR-uni": "disc.", "MLP-uni": "disc.", "LR-uni-tfidf": "disc.",
       "MC1": "gen.", "LR-12": "disc.", "MC2": "gen.", "LR-ngram": "disc.", "HMM": "gen.", "OL-closed": "", "OL-open": ""}
# main results
L = ["\\begin{tabular}{@{}ll" + "c" * 6 + "@{}}", "\\toprule",
     " & & \\multicolumn{3}{c}{Window length (clean)} & \\multicolumn{3}{c}{50 characters} \\\\",
     "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
     "Model & Paradigm & 20 & 50 & 100 & stripped & translit. & shuffled \\\\"]
for gname, mods in GROUPS:
    L += ["\\midrule", f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{gname}}}}} \\\\"]
    for mo in mods:
        L.append(f"{SHOW[mo]} & {PAR[mo]} & " + " & ".join(cell("main", c, c, mo) for c in CONDS) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(C_MS, "table_main.tex"), "w").write("\n".join(L) + "\n")

# trained on clean 50-character windows: length control, diacritic shift, mixture
SM = ["NB", "LR-uni", "MLP-uni", "LR-uni-tfidf", "MC1", "LR-12", "MC2", "LR-ngram", "HMM"]
L = ["\\begin{tabular}{@{}l" + "c" * 7 + "@{}}", "\\toprule",
     " & \\multicolumn{5}{c}{Trained on clean 50-character windows} & \\multicolumn{2}{c}{Trained on a mixture} \\\\",
     "\\cmidrule(lr){2-6}\\cmidrule(lr){7-8}",
     " & \\multicolumn{3}{c}{tested on clean windows of} & \\multicolumn{2}{c}{tested on 50 characters} & \\multicolumn{2}{c}{tested on 50 characters} \\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
     "Model & 20 & 50 & 100 & stripped & translit. & clean & stripped \\\\", "\\midrule"]
for mo in SM:
    vals = [cell("lenctrl", "len50", t, mo, sd=False) for t in ("len20", "len50", "len100")]
    vals += [cell("shift", "len50", t, mo, sd=False) for t in ("nodiac50", "translit50")]
    vals += [cell("mix", "mix50", t, mo, sd=False) for t in ("len50", "nodiac50")]
    L.append(f"{SHOW[mo]} & " + " & ".join(vals) + " \\\\")
L.append(f"{SHOW['OL-closed']} & " + " & ".join(
    [cell("main", t, t, "OL-closed", sd=False) for t in ("len20", "len50", "len100", "nodiac50", "translit50")]
    + ["", ""]) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(C_MS, "table_settings.tex"), "w").write("\n".join(L) + "\n")

# other treebanks: loss of accuracy against the in-source windows of the same languages, by family (points)
_FAMX = {"free": ["NB", "LR-uni", "MLP-uni", "LR-uni-tfidf"], "aware": ["MC1", "LR-12", "MC2", "LR-ngram", "HMM"]}
for src_, ins_ in (("pud", "insrc"), ("gsd", "insrc-espt"), ("fictree", "insrc-cs")):
    for fam_, mods_ in _FAMX.items():
        loss_ = [100 * (get("xsource", "len50", ins_, mo_) - get("xsource", "len50", src_, mo_)) for mo_ in mods_]
        assert not any(pd.isna(v_) for v_ in loss_), (src_, fam_)
        m(f"Cxsloss@{src_}@{fam_}@min", f"{min(loss_):.1f}".replace("-", "$-$"))
        m(f"Cxsloss@{src_}@{fam_}@max", f"{max(loss_):.1f}".replace("-", "$-$"))
        print("loss on", src_, fam_, [round(v_, 2) for v_ in loss_])
_ins = [100 * get("xsource", "len50", "insrc", mo_) for mo_ in _FAMX["aware"]]
m("Cxsinsrc@aware@min", f"{min(_ins):.1f}")
m("Cxsinsrc@aware@max", f"{max(_ins):.1f}")
# other treebanks: each other source next to the in-source windows of the same languages
XS = [("insrc", "in-source"), ("pud", "PUD"), ("insrc-espt", "in-source"), ("gsd", "GSD"), ("insrc-cs", "in-source"),
      ("fictree", "FicTree")]
have = {x.split("\\csname ")[1].split("\\endcsname")[0] for x in mac}
L = ["\\begin{tabular}{@{}l" + "c" * 6 + "@{}}", "\\toprule",
     " & \\multicolumn{2}{c}{es, pt, cs} & \\multicolumn{2}{c}{es, pt} & \\multicolumn{2}{c}{cs} \\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
     "Test windows from & " + " & ".join(n for _, n in XS) + " \\\\", "\\midrule"]
for mo in SM:
    L.append(f"{SHOW[mo]} & " + " & ".join(cell("xsource", "len50", k, mo, sd=False) for k, _ in XS) + " \\\\")
L.append("\\midrule")
for key, lab in (("xsrc_order_disc_matched", "Gain: LR-123 $-$ LR-1"), ("xsrc_order_gen_bigram", "Gain: MC1 $-$ NB")):
    L.append(f"{lab} & " + " & ".join(f"\\Cx{{Cb@{key}@{k}@diff}}" if f"Cb@{key}@{k}@diff" in have else "n/a"
                                      for k, _ in XS) + " \\\\")
for key, lab in (("xsrc_did_disc", "Change of the LR gain"), ("xsrc_did_gen", "Change of the MC gain")):
    L.append(f"{lab} & " + " & ".join(
        (f"\\multicolumn{{2}}{{c}}{{\\CI{{{key}@{src}}}}}" if f"Cb@{key}@{src}@diff" in have
         else "\\multicolumn{2}{c}{n/a}") for src in ("pud", "gsd", "fictree")) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(C_MS, "table_xsource.tex"), "w").write("\n".join(L) + "\n")

# re-tuned on each condition (appendix)
L = ["\\begin{tabular}{@{}l" + "c" * 6 + "@{}}", "\\toprule",
     " & \\multicolumn{3}{c}{Window length (clean)} & \\multicolumn{3}{c}{50 characters} \\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
     "Model & 20 & 50 & 100 & stripped & translit. & shuffled \\\\", "\\midrule"]
for mo in ["NB", "LR-uni", "MLP-uni", "LR-uni-tfidf", "MC1", "LR-12", "MC2", "LR-ngram", "HMM"]:
    L.append(f"{SHOW[mo]} & " + " & ".join(cell("retuned", c, c, mo) for c in CONDS) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(C_MS, "table_retuned.tex"), "w").write("\n".join(L) + "\n")

# macro-F1 by condition and per-language F1 at 50 characters (appendix)
L = ["\\begin{tabular}{@{}l" + "c" * 6 + "c" * 6 + "@{}}", "\\toprule",
     " & \\multicolumn{6}{c}{Macro-F1 (\\%)} & \\multicolumn{6}{c}{Per-language F1 at 50 characters (\\%)} \\\\",
     "\\cmidrule(lr){2-7}\\cmidrule(lr){8-13}",
     "Model & 20 & 50 & 100 & strip. & transl. & shuf. & es & pt & cs & sk & da & nb \\\\", "\\midrule"]
for mo in MODELS + OL:
    v1 = [pct(get("main", c, c, mo, "mf1")) if pd.notna(get("main", c, c, mo, "mf1")) else "n/a" for c in CONDS]
    v2 = [pct(get("main", "len50", "len50", mo, f"f1_{l}")) if pd.notna(get("main", "len50", "len50", mo, f"f1_{l}"))
          else "n/a" for l in LD.LANGS]
    L.append(f"{SHOW[mo]} & " + " & ".join(v1 + v2) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(C_MS, "table_f1.tex"), "w").write("\n".join(L) + "\n")

# HMM variants (appendix): test accuracy, mean over seeds, with the first-submission floor and the selected one
assert hmm_tab is not None, "results/hmm_eps.csv is missing: run lid_revision_hmm_eval.py first"
if True:
    be = int(round(np.log10(best_eps)))

    def hv(model, e, split="test"):
        r = hmm_tab[(hmm_tab.model == model) & (np.round(np.log10(hmm_tab.eps)).astype(int) == e) & (hmm_tab.split == split)]
        if not len(r):
            return "n/a"
        if r["count"].iloc[0] != 3:  # a variant without all three seeds: allowed only in a test run (checked at the end)
            PARTIAL.append((model, e, split, int(r["count"].iloc[0])))
            return "n/a"
        return f"{pct(r['mean'].iloc[0])} $\\pm$ {pct(r['std'].iloc[0])}"

    L = ["\\begin{tabular}{@{}llcccc@{}}", "\\toprule",
         " & & \\multicolumn{2}{c}{Clean, 50 characters} & \\multicolumn{2}{c}{Stripped, 50 characters} \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
         f"States & Start & floor $10^{{-3}}$ & floor $10^{{{be}}}$ & floor $10^{{-3}}$ & floor $10^{{{be}}}$ \\\\", "\\midrule"]
    for lab, start, mk, mk_nd in [("1", "random", "HMM-1", None), ("32", "random", "HMM-32", "HMM-32@nodiac50"),
                                  ("64", "random", "HMM", "HMM@nodiac50"),
                                  ("128", "random", "HMM-128", None),
                                  ("$|V|$", "bigram chain, no EM", "HMM-chainstart", "HMM-chainstart@nodiac50"),
                                  ("$|V|$", "bigram chain, 200 EM iterations", "HMM-chaineq", "HMM-chaineq@nodiac50")]:
        L.append(f"{lab} & {start} & {hv(mk, -3)} & {hv(mk, be)} & "
                 f"{hv(mk_nd, -3) if mk_nd else 'n/a'} & {hv(mk_nd, be) if mk_nd else 'n/a'} \\\\")
    for it in (400, 600):
        L.append(f"64, {it} EM iterations & random & {hv(f'HMM-it{it}', -3)} & {hv(f'HMM-it{it}', be)} & n/a & n/a \\\\")
    L += ["\\midrule",
          f"\\multicolumn{{2}}{{@{{}}l}}{{Naive Bayes}} & \\multicolumn{{2}}{{c}}{{{cell('main', 'len50', 'len50', 'NB', sd=True)}}} & "
          f"\\multicolumn{{2}}{{c}}{{{cell('main', 'nodiac50', 'nodiac50', 'NB', sd=True)}}} \\\\",
          f"\\multicolumn{{2}}{{@{{}}l}}{{MC1}} & \\multicolumn{{2}}{{c}}{{{cell('main', 'len50', 'len50', 'MC1', sd=True)}}} & "
          f"\\multicolumn{{2}}{{c}}{{{cell('main', 'nodiac50', 'nodiac50', 'MC1', sd=True)}}} \\\\",
          f"\\multicolumn{{2}}{{@{{}}l}}{{MC2}} & \\multicolumn{{2}}{{c}}{{{cell('main', 'len50', 'len50', 'MC2', sd=True)}}} & "
          f"\\multicolumn{{2}}{{c}}{{{cell('main', 'nodiac50', 'nodiac50', 'MC2', sd=True)}}} \\\\",
          "\\bottomrule", "\\end{tabular}"]
    open(os.path.join(C_MS, "table_hmm.tex"), "w").write("\n".join(L) + "\n")

# HMMs in every condition (appendix): 32 states (first-version runs, floor 1e-3, made before the grid was
# extended), 64 states with the first-version floor and with the selected floor, and MC1 for reference
C5 = ["len20", "len50", "len100", "nodiac50", "shuffle50"]
L = ["\\begin{tabular}{@{}l" + "c" * 5 + "@{}}", "\\toprule",
     " & \\multicolumn{3}{c}{Window length (clean)} & \\multicolumn{2}{c}{50 characters} \\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
     "Model & 20 & 50 & 100 & stripped & shuffled \\\\", "\\midrule"]
for lab, setting, mo in [("HMM, 32 states, floor $10^{-3}$", "main", "HMM32"),
                         ("HMM, 64 states, floor $10^{-3}$", "main-eps1e-3", "HMM"),
                         ("HMM, 64 states, selected floor", "main", "HMM"), ("MC1", "main", "MC1")]:
    L.append(f"{lab} & " + " & ".join(cell(setting, c, c, mo) for c in C5) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(C_MS, "table_hmm32.tex"), "w").write("\n".join(L) + "\n")

# design table: ten classifiers, their features and grids (validation accuracy on clean 50-character windows, seed 0)
t_old = pd.read_csv(os.path.join(C_RES, "tuning_clean50_val.csv"))
t_rev = pd.read_csv(os.path.join(C_RES, "tuning_revision.csv"))
t_rev = t_rev[(t_rev.condition == "len50") & (t_rev.extended == 0)]  # the five-value grids
assert not t_rev.duplicated(["model", "config"]).any(), "duplicate tuning rows"
sel_fixed = json.load(open(os.path.join(C_RES, "selected_hyperparameters_revision.json")))["fixed"]
sel_fixed["HMM"] = json.load(open(os.path.join(C_RES, "selected_hyperparameters.json")))["HMM"]
FEAT = {"NC": "unigram frequencies", "NB": "unigram counts", "LR-uni": "standardised unigram counts",
        "MLP-uni": "standardised unigram counts", "LR-uni-tfidf": "TF-IDF 1-grams", "MC1": "bigram transitions",
        "LR-12": "TF-IDF 1-2-grams", "MC2": "trigram transitions", "LR-ngram": "TF-IDF 1-3-grams",
        "HMM": "latent states"}
PN = {"NB": "$\\alpha$", "LR-uni": "$C$", "MLP-uni": "hidden layers", "MC1": "$k$", "MC2": "$k$", "LR-uni-tfidf": "$C$",
      "LR-12": "$C$", "LR-ngram": "$C$", "HMM": "states"}
L = ["\\begin{tabular}{@{}lllp{5.1cm}@{}}", "\\toprule",
     "Model & Paradigm & Features & Grid (validation accuracy, \\%) \\\\"]
for gname, mods in GROUPS[:-1]:
    L += ["\\midrule", f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{gname}}}}} \\\\"]
    for mo in mods:
        g = t_old[t_old.model == mo] if mo in set(t_old.model) else t_rev[t_rev.model == mo]
        if mo == "NC":
            cells = f"none ({100 * g.val_acc.iloc[0]:.1f})"
        else:
            items = []
            for _, r in g.iterrows():
                cfg = json.loads(r.config)
                v = list(cfg.values())[0]
                vs = ("$" + "\\times".join(str(x) for x in v) + "$") if isinstance(v, list) else f"{v:g}"
                best_v = list(sel_fixed[mo].values())[0]
                is_best = (list(v) == list(best_v)) if isinstance(v, list) else (float(v) == float(best_v))
                txt = f"{vs} ({100 * r.val_acc:.1f})"
                items.append("\\textbf{" + txt + "}" if is_best else txt)
            cells = PN[mo] + ": " + ", ".join(items)
        L.append(f"{SHOW[mo]} & {PAR[mo]} & {FEAT[mo]} & {cells} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(C_MS, "table_design.tex"), "w").write("\n".join(L) + "\n")

# divergence table with the within-language baseline (mean over three seeds)
dv_path = os.path.join(C_RES, "pair_divergence_rev.csv")
if os.path.exists(dv_path):
    dv = pd.read_csv(dv_path).groupby(["kind", "pair", "order"])[["jsd_between", "jsd_within", "jsd_excess"]].mean()
    pn = {"es-pt": "Spanish/Portuguese", "cs-sk": "Czech/Slovak", "da-nb": "Danish/Bokm{\\aa}l"}
    L = ["\\begin{tabular}{@{}llcccccc@{}}", "\\toprule",
         " & & \\multicolumn{3}{c}{With diacritics} & \\multicolumn{3}{c}{Stripped} \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
         "Pair & & unigrams & bigrams & trigrams & unigrams & bigrams & trigrams \\\\", "\\midrule"]
    for pair in ["es-pt", "cs-sk", "da-nb"]:
        for k, (col, lab) in enumerate((("jsd_between", "between languages"), ("jsd_within", "within (baseline)"),
                                        ("jsd_excess", "excess"))):
            vals = [dv.loc[(kind, pair, o), col] for kind in ("clean", "nodiac") for o in (1, 2, 3)]
            L.append(f"{pn[pair] if k == 0 else ''} & {lab} & " + " & ".join(f"{v:.4f}" for v in vals) + " \\\\")
        if pair != "da-nb":
            L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(C_MS, "table_jsd.tex"), "w").write("\n".join(L) + "\n")

# key contrasts with cluster-bootstrap intervals (main text)
bc_path = os.path.join(C_RES, "bootstrap_contrasts.csv")
if os.path.exists(bc_path):
    bc = pd.read_csv(bc_path).set_index("contrast")

    def ci(name, scale="diff"):
        if name not in bc.index:
            return "n/a"
        r = bc.loc[name]

        def nm(x, d):
            v = round(float(x), d) + 0.0
            t = f"{v:.{d}f}"
            return "$-$" + t[1:] if t.startswith("-") else t

        if scale == "diff":
            return f"{nm(r['diff'], 1)} [{nb(r.ci95_lo, 1)}, {nb(r.ci95_hi, 1)}]"
        if scale == "rer":
            return f"{nm(r.rer, 0)} [{nb(r.rer_lo, 0)}, {nb(r.rer_hi, 0)}]"
        return f"{nm(r.logodds, 2)} [{nb(r.logodds_lo, 2)}, {nb(r.logodds_hi, 2)}]"

    rowsC = [("Gain from order", [("LR-123 $-$ LR-1", "order_disc_matched"), ("LR-12 $-$ LR-1", "order_disc_bigram"),
                                  ("MC2 $-$ NB", "order_gen_trigram"), ("MC1 $-$ NB", "order_gen_bigram")]),
             ("Discriminative minus generative at matched order",
              [("LR-123 $-$ MC2", "paradigm_tri"), ("LR-12 $-$ MC1", "paradigm_bi"), ("LR-1 $-$ NB", "paradigm_uni")])]
    L = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
         "Contrast & $L$ & Difference (points) & Error reduction (\\%) & Log-odds difference \\\\"]
    for gname, items in rowsC:
        L += ["\\midrule", f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{gname}}}}} \\\\"]
        for lab, key in items:
            for k, c in enumerate(["len20", "len50", "len100"]):
                L.append(f"{lab if k == 0 else ''} & {c[3:]} & {ci(f'{key}@{c}')} & {ci(f'{key}@{c}', 'rer')} & "
                         f"{ci(f'{key}@{c}', 'lor')} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(C_MS, "table_contrasts.tex"), "w").write("\n".join(L) + "\n")

# ------------------------------------------------------------------ tables of the second revision
def nm2(x, d=1):
    v = round(float(x), d) + 0.0
    t = f"{v:.{d}f}"
    return "$-$" + t[1:] if t.startswith("-") else t


def rb(x, ref=1.0, d=2):
    """A bound of a ratio: more decimals when it would print as the reference value without being equal to it."""
    for dd in (d, d + 1, d + 2):
        t = f"{round(float(x), dd):.{dd}f}"
        if float(t) != ref or float(x) == ref:
            break
    return t


# (a) other treebanks by language: the change of the gains from order on two ceiling-insensitive scales (third revision:
# Czech text from other sources is no longer pooled with Spanish and Portuguese)
xs_path = os.path.join(C_RES, "xsource_scales.csv")
xsc = pd.read_csv(xs_path).set_index(["source", "contrast", "scale"])
xl = pd.read_csv(os.path.join(C_RES, "xsource_by_language.csv"))
xlb = xl[xl.unit == "block"].set_index(["subset", "contrast", "scale"])
SUBL = (("pud-cs", "PUD, cs"), ("fictree-cs", "FicTree, cs"), ("pud-espt", "PUD, es+pt"), ("gsd-espt", "GSD, es+pt"), ("gsd-es", "GSD, es"),
        ("gsd-pt", "GSD, pt"))
GL = (("gen", "MC1 $-$ NB"), ("gen3", "MC2 $-$ NB"), ("hmm", "HMM $-$ NB"), ("disc2", "LR-12 $-$ LR-1"), ("disc", "LR-123 $-$ LR-1"))
L = ["\\begin{tabular}{@{}llcccccc@{}}", "\\toprule",
     " & & \\multicolumn{3}{c}{Error reduction (\\%)} & \\multicolumn{3}{c}{Log-odds difference} \\\\",
     "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
     "Windows & Gain & in-source & other & change & in-source & other & change \\\\", "\\midrule"]
for i_, (sub_, lab) in enumerate(SUBL):
    for k_, (g_, gl) in enumerate(GL):
        cells = []
        for sc_, d_ in (("rer", 0), ("lor", 2)):
            r_ = xlb.loc[(sub_, g_, sc_)]
            cells += [nm2(r_.gain_in_source, d_), nm2(r_.gain_other, d_),
                      f"{nm2(r_.change, d_)} [{nb(r_.ci95_lo, d_)}, {nb(r_.ci95_hi, d_)}]"]
        L.append(f"{lab if k_ == 0 else ''} & {gl} & " + " & ".join(cells) + " \\\\")
    if i_ < len(SUBL) - 1:
        L.append("\\addlinespace")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(C_MS, "table_xsource_scales.tex"), "w").write("\n".join(L) + "\n")

# (a2) error factors by language and the share of the Czech windows that are assigned to Slovak
xle = pd.read_csv(os.path.join(C_RES, "xsource_by_language_errors.csv"))
xleb = xle[xle.unit == "block"]
XF = xleb[xleb.quantity == "error factor"].set_index(["subset", "model"])
XC = xleb[xleb.quantity == "cs-to-sk"].set_index(["subset", "model"])
LEARNED = ["NB", "LR-uni", "MLP-uni", "LR-uni-tfidf", "MC1", "LR-12", "MC2", "LR-ngram", "HMM"]
L = ["\\begin{tabular}{@{}l" + "c" * len(SUBL) + "@{}}", "\\toprule", "Model & " + " & ".join(lab for _, lab in SUBL) + " \\\\", "\\midrule"]
for mo in LEARNED:
    L.append(f"{SHOW[mo]} & " + " & ".join(
        f"{nm2(XF.loc[(s_, mo), 'value'], 1)} [{rb(XF.loc[(s_, mo), 'ci95_lo'], 1.0, 1)}, {rb(XF.loc[(s_, mo), 'ci95_hi'], 1.0, 1)}]" for s_, _ in SUBL) + " \\\\")
    if mo == "LR-uni-tfidf":
        L.append("\\addlinespace")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(C_MS, "table_xsource_factors.tex"), "w").write("\n".join(L) + "\n")
L = ["\\begin{tabular}{@{}lccccc@{}}", "\\toprule", " & & \\multicolumn{2}{c}{PUD} & \\multicolumn{2}{c}{FicTree} \\\\",
     "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}", "Model & In-source & share & change & share & change \\\\", "\\midrule"]
for mo in LEARNED:
    a_, b_ = XC.loc[("pud-cs", mo)], XC.loc[("fictree-cs", mo)]
    L.append(f"{SHOW[mo]} & {nm2(a_.in_source)} & {nm2(a_.other)} & {nm2(a_.value)} [{nb(a_.ci95_lo)}, {nb(a_.ci95_hi)}] & "
             f"{nm2(b_.other)} & {nm2(b_.value)} [{nb(b_.ci95_lo)}, {nb(b_.ci95_hi)}] \\\\")
    if mo == "LR-uni-tfidf":
        L.append("\\addlinespace")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(C_MS, "table_cssk.tex"), "w").write("\n".join(L) + "\n")
for mo in ("MC1", "HMM"):
    m(f"Ccs2sk2@fictree-cs@{mo}", f"{XC.loc[('fictree-cs', mo), 'other']:.2f}")

# (a3) one summary per test set (fourth revision): the mean of the changes of the five log-odds gains from order, the
# geometric-mean error factors of the two model families with their ratio, and the share of the windows on which
# the unigram model of the same paradigm is right and the order-aware model is wrong
xsum = pd.read_csv(os.path.join(C_RES, "xsource_summary.csv"))
XS = xsum[xsum.unit == "block"].set_index(["test_set", "quantity"])
XSD = xsum[xsum.unit == "doc"].set_index(["test_set", "quantity"])


SUML = SUBL + (("control-pair", "Control, cs+sk"),)
L = ["\\begin{tabular}{@{}lccccccc@{}}", "\\toprule",
     " & Log-odds gains & \\multicolumn{3}{c}{Error factor} & \\multicolumn{3}{c}{Order overrides the inventory (\\%)} \\\\",
     "\\cmidrule(lr){2-2}\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
     "Test windows & mean change & free & aware & ratio & ref. & other & change \\\\", "\\midrule"]
for sub_, lab in SUML:
    a_, f_, o_ = XS.loc[(sub_, "mean log-odds change")], XS.loc[(sub_, "error-factor ratio")], XS.loc[(sub_, "override")]
    if sub_ == "control-pair":
        L.append("\\addlinespace")
    L.append(f"{lab} & {nm2(a_.value, 2)} [{nb(a_.ci95_lo, 2)}, {nb(a_.ci95_hi, 2)}] & {f_.reference:.2f} & {f_.other:.2f} & "
             f"{f_.value:.2f} [{rb(f_.ci95_lo)}, {rb(f_.ci95_hi)}] & {o_.reference:.2f} & {o_.other:.2f} & "
             f"{nm2(o_.value, 2)} [{nb(o_.ci95_lo, 2)}, {nb(o_.ci95_hi, 2)}] \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(C_MS, "table_xsummary.tex"), "w").write("\n".join(L) + "\n")

# (b) recall per language and the direction of the Czech/Slovak confusions (clean 50-character windows)
rcl = pd.read_csv(os.path.join(C_RES, "recall_by_language.csv"))
rcl = rcl[(rcl.setting == "main") & (rcl.condition == "len50")].set_index("model")
L = ["\\begin{tabular}{@{}l" + "c" * 6 + "cccc@{}}", "\\toprule",
     " & \\multicolumn{6}{c}{Recall (\\%)} & \\multicolumn{4}{c}{Windows assigned to the sister language} \\\\",
     "\\cmidrule(lr){2-7}\\cmidrule(lr){8-11}",
     "Model & es & pt & cs & sk & da & nb & cs$\\to$sk & sk$\\to$cs & da$\\to$nb & nb$\\to$da \\\\", "\\midrule"]
for mo in MODELS:
    r_ = rcl.loc[mo]
    L.append(f"{SHOW[mo]} & " + " & ".join(f"{r_[f'recall_{l}']:.1f}" for l in LD.LANGS) + " & "
             + " & ".join(f"{r_[f'to_sister_{l}']:.1f}" for l in ("cs", "sk", "da", "nb")) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(C_MS, "table_recall.tex"), "w").write("\n".join(L) + "\n")

# (c) the Czech/Slovak control
ctl = pd.read_csv(os.path.join(C_RES, "control_summary.csv")).set_index(["model", "test_set", "language", "unit"])


def cv(mo, ts, lang):
    return f"{ctl.loc[(mo, ts, lang, 'block'), 'recall']:.1f}"


# every column uses the control models (15 % of the Czech and Slovak training documents removed), except the one for
# the held-out works, whose models are trained without one of the four Slovak prose works at a time. The accuracy
# over the pair is the mean of the two recalls (third revision).
cpl = pd.read_csv(os.path.join(C_RES, "control_pair.csv"))
CP = cpl[cpl.quantity == "pair accuracy"].set_index(["test_set", "model"])
L = ["\\begin{tabular}{@{}lccccccc@{}}", "\\toprule",
     " & \\multicolumn{2}{c}{Czech recall (\\%)} & \\multicolumn{3}{c}{Slovak recall (\\%)} & \\multicolumn{2}{c}{Pair (\\%)} \\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}",
     " & official & held-out & official & held-out & held-out & official & held-out \\\\",
     "Model & test & documents & test & documents & works & test & documents \\\\", "\\midrule"]
for mo in ["NB", "LR-uni", "MLP-uni", "LR-uni-tfidf", "MC1", "LR-12", "MC2", "LR-ngram", "HMM"]:
    L.append(f"{SHOW[mo]} & {cv(mo, 'official, control models', 'cs')} & {cv(mo, 'held-out documents', 'cs')} & "
             f"{cv(mo, 'official, control models', 'sk')} & {cv(mo, 'held-out documents', 'sk')} & "
             f"{cv(mo, 'held-out works', 'sk')} & {CP.loc[('offctl', mo), 'value']:.1f} & {CP.loc[('held', mo), 'value']:.1f} \\\\")
    if mo == "LR-uni-tfidf":
        L.append("\\addlinespace")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(C_MS, "table_control.tex"), "w").write("\n".join(L) + "\n")

# (c2) the gains from order and the paradigm differences in the control: official test windows against held-out
# documents, same models, in points and in log-odds, for the pair and for the recall of each language
csc = pd.read_csv(os.path.join(C_RES, "control_scales.csv")).set_index(["test_set", "language", "contrast", "scale"])
cpg = pd.read_csv(os.path.join(C_RES, "control_pair_gains.csv")).set_index(["contrast", "scale"])
L = ["\\begin{tabular}{@{}llcccccc@{}}", "\\toprule",
     " & & \\multicolumn{3}{c}{Difference (points)} & \\multicolumn{3}{c}{Log-odds difference} \\\\",
     "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
     " & Contrast & official & held-out & change & official & held-out & change \\\\", "\\midrule"]
CG = (("gen2", "MC1 $-$ NB"), ("disc2", "LR-12 $-$ LR-1"), ("gen3", "MC2 $-$ NB"), ("disc3", "LR-123 $-$ LR-1"),
      ("para2", "LR-12 $-$ MC1"), ("para3", "LR-123 $-$ MC2"))
for i_, (lang_, ll) in enumerate((("pair", "Pair"), ("sk", "Slovak"), ("cs", "Czech"))):
    for k_, (g_, gl) in enumerate(CG):
        cells = []
        for sc_, d_ in (("pts", 1), ("lor", 2)):
            if lang_ == "pair":
                r_ = cpg.loc[(g_, sc_)]
                off_, held_ = r_.gain_official, r_.gain_held
            else:
                r_ = csc.loc[("held", lang_, g_, sc_)]
                off_, held_ = r_.gain_official, r_.gain_control
            cells += [nm2(off_, d_), nm2(held_, d_), f"{nm2(r_.change, d_)} [{nb(r_.ci95_lo, d_)}, {nb(r_.ci95_hi, d_)}]"]
        L.append(f"{ll if k_ == 0 else ''} & {gl} & " + " & ".join(cells) + " \\\\")
    if i_ < 2:
        L.append("\\addlinespace")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(C_MS, "table_control_gains.tex"), "w").write("\n".join(L) + "\n")

# (d) contrasts by language pair, with blocks and with documents as resampling units
PN2 = {"es-pt": "Spanish/Portuguese", "cs-sk": "Czech/Slovak", "da-nb": "Danish/Bokm{\\aa}l"}
L = ["\\begin{tabular}{@{}llccc@{}}", "\\toprule",
     "Contrast & Pair & Difference & Interval, blocks & Interval, documents \\\\", "\\midrule"]
for lab, key in (("LR-123 $-$ LR-1", "order_disc_matched"), ("MC2 $-$ NB", "order_gen_trigram"), ("MC1 $-$ NB", "order_gen_bigram"),
                 ("HMM $-$ MC1", "hmm_mc1"), ("LR-123 $-$ MC2", "paradigm_tri"), ("LR-12 $-$ MC1", "paradigm_bi")):
    for k_, pr in enumerate(("es-pt", "cs-sk", "da-nb")):
        rb, rd = bc.loc[f"pair_{key}@{pr}@block"], bc.loc[f"pair_{key}@{pr}@doc"]
        doc_ci = "n/a" if pr == "da-nb" else f"[{nb(rd.ci95_lo)}, {nb(rd.ci95_hi)}]"
        L.append(f"{lab if k_ == 0 else ''} & {PN2[pr]} & {nm2(rb['diff'])} & [{nb(rb.ci95_lo)}, {nb(rb.ci95_hi)}] & {doc_ci} \\\\")
    L.append("\\addlinespace")
L = L[:-1] + ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(C_MS, "table_pairs.tex"), "w").write("\n".join(L) + "\n")

# (e) discriminative minus generative at matched order: fixed and re-tuned hyperparameters, and under shift
L = ["\\begin{tabular}{@{}llcc@{}}", "\\toprule",
     "Contrast & Windows & Fixed hyperparameters & Re-tuned \\\\", "\\midrule"]
CL = [("len20", "clean, 20", "{k}@len20", "{k}_retuned@len20"), ("len50", "clean, 50", "{k}@len50", "{k}_retuned@len50"),
      ("len100", "clean, 100", "{k}@len100", "{k}_retuned@len100"),
      ("lc20", "clean, 20, trained on 50", "{k}_lenctrl@len20", None),
      ("nodiac50", "stripped, retrained", "{k}@nodiac50", "{k}_retuned@nodiac50"),
      ("shift", "stripped, trained on clean", "{k}_shift@nodiac50", None),
      ("shuffle50", "shuffled, retrained", "{k}@shuffle50", "{k}_retuned@shuffle50")]
for lab, key in (("LR-123 $-$ MC2", "paradigm_tri"), ("LR-12 $-$ MC1", "paradigm_bi"), ("LR-1 $-$ NB", "paradigm_uni")):
    for k_, (_, wl, f1_, f2_) in enumerate(CL):
        L.append(f"{lab if k_ == 0 else ''} & {wl} & {ci(f1_.format(k=key))} & {ci(f2_.format(k=key)) if f2_ else 'n/a'} \\\\")
    L.append("\\addlinespace")
L = L[:-1] + ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(C_MS, "table_paradigm.tex"), "w").write("\n".join(L) + "\n")

# (f) spread of the divergence estimates over the three seeds
if os.path.exists(dv_path):
    _sd = pd.read_csv(dv_path).groupby(["kind", "pair", "order"])[["jsd_between", "jsd_excess"]].std()
    m("Cjsdsdmax", f"{_sd.values.max():.4f}")

# ------------------------------------------------------------------ edge of the grid, fixed configurations
_PARAMS = {"NB": "alpha", "MC1": "k", "MC2": "k", "LR-uni": "C", "LR-uni-tfidf": "C", "LR-12": "C", "LR-ngram": "C"}
_edge = {}
for mo_, par_ in _PARAMS.items():
    g_ = (t_old[t_old.model == mo_] if mo_ in set(t_old.model) else t_rev[t_rev.model == mo_]).copy()
    g_["v"] = [json.loads(c_)[par_] for c_ in g_.config]
    g_ = g_.sort_values("v").reset_index(drop=True)
    assert len(g_) == 5, (mo_, len(g_))
    i_ = int(g_.index[g_.v == float(sel_fixed[mo_][par_])][0])
    assert g_.val_acc[i_] == g_.val_acc.max(), mo_
    if i_ in (0, len(g_) - 1):
        _edge[mo_] = 100 * (g_.val_acc[i_] - g_.val_acc[1 if i_ == 0 else len(g_) - 2])
        m(f"Cedgegap@{mo_}", f"{_edge[mo_]:.1f}")
m("Cedgemodels", ", ".join(SHOW[k_] for k_ in _edge))
_rest = [v_ for k_, v_ in _edge.items() if k_ != "LR-uni-tfidf"]
m("Cedgegapmaxrest", f"{max(_rest):.2f}")
print("fixed configurations at the edge of the grid (gap to the neighbour, points):", {k_: round(v_, 2) for k_, v_ in _edge.items()})


def have_macro(name_):
    """Value of a macro that is already in the list (the last definition wins, as in LaTeX)."""
    v_ = [x_.split("\\endcsname{", 1)[1][:-1] for x_ in mac if x_.startswith("\\expandafter\\def\\csname %s\\endcsname{" % name_)]
    assert v_, name_
    return v_[-1]


def both(a_, b_, verb="reach", unit="\\,\\%"):
    """Phrase for two numbers that may coincide after rounding."""
    return f"both {verb} {a_}{unit}" if a_ == b_ else f"{verb} {a_} and {b_}{unit}"


m("Cphrase@bigram50", both(pct(get("main", "len50", "len50", "MC1")), pct(get("main", "len50", "len50", "LR-12"))))
if os.path.exists(bc_path):
    a_ = f"{abs(bc.loc['lenctrl_len20@LR-uni-tfidf', 'diff']):.1f}"
    b_ = f"{abs(bc.loc['lenctrl_len100@LR-uni-tfidf', 'diff']):.1f}"
    assert bc.loc["lenctrl_len20@LR-uni-tfidf", "diff"] < 0 and bc.loc["lenctrl_len100@LR-uni-tfidf", "diff"] < 0
    m("Cphrase@lr1lenctrl", f"loses {a_} points at both 20 and 100 characters" if a_ == b_
      else f"loses {a_} points at 20 characters and {b_} at 100")
if os.path.exists(bc_path):
    a_, b_ = have_macro("Cb@hmm_mc1@len20@pholm"), have_macro("Cb@hmm_mc1@nodiac50@pholm")
    m("Cphrase@hmmp", f"$p_\\mathrm{{Holm}}{a_}$ for both" if a_ == b_
      else f"$p_\\mathrm{{Holm}}{a_}$ and $p_\\mathrm{{Holm}}{b_}$")
if os.path.exists(tim_path):
    _t = tm.set_index("model").cpu_seconds
    a_, b_ = f"{_t['MC1']:.2f}", f"{_t['MC2']:.2f}"
    m("Cphrase@chaincpu", f"{a_}\\,s for each of the chains MC1 and MC2" if a_ == b_
      else f"{a_}\\,s for MC1 and {b_}\\,s for the trigram chain MC2")

# ------------------------------------------------------------------ design of the Czech/Slovak control
_cd = json.load(open(os.path.join(C_RES, "control_design.json")))
m("Cctlhold", f"{100 * _cd['hold_share']:.0f}")
m("Cctlkeep", f"{100 * (1 - _cd['hold_share']):.0f}")
for lang_, d_ in _cd["held"].items():
    m(f"Cctld@{lang_}@docs", f"{d_['n_docs']:,}".replace(",", "{,}"))
    m(f"Cctld@{lang_}@helddocs", str(d_["n_held_docs"]))
    m(f"Cctld@{lang_}@heldsents", f"{d_['n_held_sents']:,}".replace(",", "{,}"))
    m(f"Cctld@{lang_}@heldblocks", str(d_["held_blocks"]))
    m(f"Cctld@{lang_}@heldsources", str(len(d_["held_blocks_by_source"])))
for lang_, d_ in _cd["held"].items():
    v_ = d_["n_sents"] / d_["n_docs"]
    m(f"Cctld@{lang_}@sentsperdoc", f"{v_:.1f}" if v_ < 20 else f"{round(v_, -1):.0f}")
for src_ in ("orwell1984", "rozpravky"):
    m(f"Cctlh@sk@{src_}", str(_cd["held"]["sk"]["held_blocks_by_source"][src_]))
for w_, d_ in _cd["works"].items():
    m(f"Cctlw@{w_}@sents", f"{d_['sentences']:,}".replace(",", "{,}"))
    m(f"Cctlw@{w_}@blocks", str(d_["work_blocks"]))

# control models against the reference models on the same official test windows: the two differ only in the Czech and
# Slovak training windows (85 % of the documents, resampled) and, for the HMM and the MLP, in the random start
_cs = pd.read_csv(os.path.join(C_RES, "control_summary.csv"))
_cs = _cs[_cs.unit == "block"].pivot_table(index=["model", "language"], columns="test_set", values="recall")
_dref = (_cs["official, control models"] - _cs["official, reference models"]).dropna()
assert len(_dref) == 20, len(_dref)  # ten models, two languages
_at = _dref.abs().idxmax()
m("Cctlrefmax", f"{_dref.abs().max():.1f}")
m("Cctlrefmaxat", SHOW[_at[0]] + " on " + {"cs": "Czech", "sk": "Slovak"}[_at[1]])
m("Cctlrefmed", f"{_dref.abs().median():.1f}")
for (mo_, lang_), v_ in _dref.items():
    m(f"Cctlref@{mo_}@{lang_}", f"{v_:+.1f}".replace("-", "$-$"))

# the nearest-centroid baseline under mixture training: loss on clean windows (points)
if "diac_mix_on_clean@NC" in bc.index:
    m("Cnc@mixcost", f"{-bc.loc['diac_mix_on_clean@NC', 'diff']:.1f}")

# ------------------------------------------------------------------ EM iterations of the HMMs of the tuning grid (seed 0)
_tvh = pd.read_csv(os.path.join(C_RES, "tuning_clean50_val.csv"))
_W6 = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "all six"}
EM_EARLY = {}
for _, r_ in _tvh[_tvh.model == "HMM"].iterrows():
    S_, it_ = json.loads(r_["config"])["n_states"], json.loads(r_["info"])["em_iters"]
    early_ = [i_ for i_ in it_ if i_ < 200]
    EM_EARLY[S_] = len(early_)
    m(f"Cemearly@{S_}@n", _W6[len(early_)])
    if early_:
        m(f"Cemearly@{S_}@min", str(min(early_)))
        m(f"Cemearly@{S_}@max", str(max(early_)))

# ------------------------------------------------------------------ stale-table guard
for t_ in ["table_main", "table_settings", "table_retuned", "table_f1", "table_hmm", "table_hmm32", "table_design",
           "table_jsd", "table_contrasts", "table_xsource", "table_openlid_errors", "table_xsource_scales", "table_recall",
           "table_control", "table_control_gains", "table_pairs", "table_paradigm", "table_xsource_factors", "table_cssk",
           "table_xsummary"]:
    assert os.path.getmtime(os.path.join(C_MS, t_ + ".tex")) >= T_START - 1, f"{t_}.tex was not rewritten by this run"

# ------------------------------------------------------------------ statements of the text that the numbers must support
EXJ = json.load(open(os.path.join(C_RES, "extra_macros_rev.json")))
CHK = []


def claim(ok, what):
    if not bool(ok):
        CHK.append(what)


def excl0(r_):
    return r_.ci95_lo > 0 or r_.ci95_hi < 0


# Sect. 5.2: paradigm at matched order
claim(bc.loc["paradigm_tri@len100", "rer_lo"] < 0 < bc.loc["paradigm_tri@len100", "rer_hi"], "5.2 the relative scale does not separate LR-123 and MC2 at 100 characters")
claim(all(bc.loc[f"paradigm_{o_}@{c_}", "equivalent"] for o_ in ("uni", "bi", "tri") for c_ in ("len50", "len100")), "5.2 every pair equivalent at 50 and 100 characters")
claim(not excl0(bc.loc["paradigm_uni@len20"]) and not excl0(bc.loc["paradigm_bi@len20"]), "5.2 unigram and bigram pairs at 20 characters include zero")
claim(bc.loc["paradigm_tri_retuned@len20", "equivalent"], "5.2 re-tuned trigram pair equivalent at 20 characters")
claim(bc.loc["paradigm_tri_lenctrl@len20", "diff"] < 0, "5.2 MC2 ahead in the length control at 20 characters")
claim(EXJ["Cparamaxretunedat"] == "paradigm_bi_retuned@len20", "5.2 largest re-tuned paradigm difference is LR-12 against MC1 at 20 characters")
# Sect. 5.4: stripped against transliterated windows
claim(EXJ["Ctranslitsamplemaxat"] == "translit_vs_stripped@cs-sk@MC2", "5.4 largest sampling difference is MC2 on Czech/Slovak")
# Sect. 5.5: shuffling
for k_ in ("shuffle_lrngram_lrunitfidf@main", "shuffle_lr12_lrunitfidf@main", "shuffle_mc1_nb@main", "order_gen_trigram@shuffle50",
           "shuffle_lrngram_lrunitfidf@retuned", "shuffle_mc1_nb@retuned"):
    claim(bc.loc[k_, "ci95_hi"] < 0, f"5.5 n-gram model below the order-free model: {k_}")
claim(bc.loc["shuffle_hmm_nb@main", "equivalent"], "5.5 HMM equivalent to naive Bayes on shuffled windows")
_tv = pd.read_csv(os.path.join(C_RES, "hmm_transition_spread.csv")).groupby("condition").tv_from_stationary
claim(_tv.max()["shuffle50"] < _tv.min()["len50"], "5.5 transition rows closer to the stationary distribution on shuffled windows, every model")
# Sect. 5.6: other treebanks (third revision: by language)
claim(bc.loc["xsrc_did_disc@pud", "p_holm"] < 0.05 and all(bc.loc[k_, "p_holm"] >= 0.05 for k_ in ("xsrc_did_disc@gsd", "xsrc_did_gen@pud", "xsrc_did_gen@gsd")),
      "5.6 only the first of the four increases in points survives the Holm adjustment")
claim(all(bc.loc[k_, "diff"] > 0 for k_ in ("xsrc_did_disc@pud", "xsrc_did_disc@gsd", "xsrc_did_gen@pud", "xsrc_did_gen@gsd")), "5.6 four increases in points")
_xl = xlb.xs("lor", level="scale")
_G5 = ["gen", "gen3", "hmm", "disc2", "disc"]
_esp = _xl.loc[[(s_, g_) for s_ in ("pud-espt", "gsd-espt", "gsd-es", "gsd-pt") for g_ in _G5]]
claim(len(_esp) == 20 and ((_esp.ci95_lo < 0) & (_esp.ci95_hi > 0)).all(), "5.6 Spanish and Portuguese: all twenty log-odds changes include zero")
claim((_esp.change > 0).any() and (_esp.change < 0).any(), "5.6 Spanish and Portuguese: changes of both signs")
_pe = _xl.loc[[("pud-espt", g_) for g_ in _G5], "change"]
claim((_pe > 0).all() and _pe.idxmin()[1] == "hmm" and _pe.idxmax()[1] == "gen3", "5.6 Spanish and Portuguese PUD: all five changes positive, from the HMM to MC2")
_ge = _xl.loc[[("gsd-es", g_) for g_ in _G5], "change"]
claim(all(_ge[("gsd-es", g_)] < -0.25 for g_ in ("gen", "disc", "hmm")) and all(abs(_ge[("gsd-es", g_)]) < 0.1 for g_ in ("gen3", "disc2")),
      "5.6 Spanish GSD: three changes negative, MC2 and LR-12 near zero")
_pc = _xl.loc[[("pud-cs", g_) for g_ in _G5], "change"]
claim(all(_pc.min() <= _ge[("gsd-es", g_)] <= _pc.max() for g_ in ("gen", "disc", "hmm")),
      "5.6 Spanish GSD: the three negative changes are of the size of the changes on Czech PUD")
_cz = _xl.loc[[(s_, g_) for s_ in ("pud-cs", "fictree-cs") for g_ in _G5]]
claim(len(_cz) == 10 and (_cz.change < 0).all(), "5.6 Czech: all ten log-odds changes are negative")
_ex = set(_xl.index[(_xl.ci95_lo > 0) | (_xl.ci95_hi < 0)])
claim(_ex == {("fictree-cs", "gen"), ("fictree-cs", "gen3"), ("fictree-cs", "hmm")}, "5.6 only the three generative changes on FicTree exclude zero (blocks as units)")
claim((_xl.p_holm_table >= 0.05).all() and len(_xl) == 30, "5.6 no change of Table 9 survives a Holm adjustment within the table")
_xld = xl[(xl.unit == "doc") & (xl.scale == "lor")].set_index(["subset", "contrast"])
claim(all(_xld.loc[("fictree-cs", g_), "ci95_hi"] < 0 for g_ in ("gen", "gen3", "hmm")), "5.6 the three generative changes on FicTree exclude zero with works as units")
for sub_ in ("pud-cs", "fictree-cs"):
    for mo_ in ("MC1", "MC2", "HMM"):
        claim(XF.loc[(sub_, mo_), "ci95_lo"] > 1, f"5.6 error factor of {mo_} on {sub_} excludes one")
        claim(1.7 <= XF.loc[(sub_, mo_), "value"] <= 2.2, f"5.6 error factor of {mo_} on {sub_} is about two")
        claim(XC.loc[(sub_, mo_), "value"] > 0, f"5.6 more Czech windows assigned to Slovak: {mo_} on {sub_}")
    for mo_ in ("NB", "LR-uni", "MLP-uni", "LR-uni-tfidf"):
        claim(XF.loc[(sub_, mo_), "ci95_lo"] < 1 < XF.loc[(sub_, mo_), "ci95_hi"], f"5.6 error factor of {mo_} on {sub_} includes one")
for mo_ in ("LR-12", "LR-ngram"):
    claim(XF.loc[("pud-cs", mo_), "ci95_lo"] < 1 < XF.loc[("pud-cs", mo_), "ci95_hi"], f"5.6 error factor of {mo_} on Czech PUD includes one")
    claim(XF.loc[("fictree-cs", mo_), "ci95_lo"] > 1, f"5.6 error factor of {mo_} on FicTree excludes one")
    claim(XC.loc[("fictree-cs", mo_), "value"] > XC.loc[("pud-cs", mo_), "value"], f"5.6 Czech-to-Slovak confusions of {mo_} grow more on FicTree than on PUD")
    claim(XC.loc[("fictree-cs", mo_), "ci95_lo"] > 0 and XC.loc[("pud-cs", mo_), "ci95_lo"] < 0 < XC.loc[("pud-cs", mo_), "ci95_hi"],
          f"5.6 change of the Czech-to-Slovak share of {mo_}: excludes zero on FicTree, includes zero on PUD")
claim(all(XF.loc[("pud-espt", mo_), "ci95_lo"] > 1 for mo_ in ("NB", "LR-uni", "MLP-uni", "LR-uni-tfidf")), "5.6 Spanish and Portuguese PUD: order-free error factors exclude one")
claim(all(XF.loc[("pud-espt", mo_), "ci95_lo"] < 1 < XF.loc[("pud-espt", mo_), "ci95_hi"] for mo_ in ("MC1", "LR-12", "MC2", "LR-ngram", "HMM")),
      "5.6 Spanish and Portuguese PUD: order-aware error factors include one")
# fourth revision: the GSD columns, the summaries per test set and the decomposition in points
_AW5, _FR4 = ["MC1", "LR-12", "MC2", "LR-ngram", "HMM"], ["NB", "LR-uni", "LR-uni-tfidf", "MLP-uni"]
_gf = XF.loc["gsd-espt"]
claim(_gf.loc[_AW5, "value"].idxmin() == "MC2" and _gf.loc[_AW5, "value"].idxmax() == "LR-ngram", "5.6 GSD together: order-aware factors range from MC2 to LR-123")
claim({mo_ for mo_ in _AW5 if _gf.loc[mo_, "ci95_lo"] > 1} == {"MC1", "LR-ngram"}, "5.6 GSD together: only the intervals of MC1 and LR-123 exclude one")
_gs = XF.loc["gsd-es"]
claim(_gs.loc[["MC1", "LR-ngram", "HMM"], "value"].min() > _gs.loc[_FR4 + ["MC2", "LR-12"], "value"].max(), "5.6 Spanish GSD: MC1, LR-123 and the HMM above the other models")
claim(set(XF.loc[[i_ for i_ in XF.index if i_[1] in LEARNED and i_[0] in dict(SUBL)], "value"].nlargest(2).index) == {("gsd-es", "MC1"), ("gsd-es", "LR-ngram")},
      "5.6 the two largest factors of Table 10 are those of MC1 and LR-123 on Spanish GSD")
_gp = XF.loc["gsd-pt"]
claim({mo_ for mo_ in _AW5 if _gp.loc[mo_, "value"] > _gp.loc[_FR4, "value"].max()} == {"LR-ngram", "HMM"}, "5.6 Portuguese GSD: only LR-123 and the HMM above the order-free factors")
claim(all(_gp.loc[mo_, "ci95_lo"] < 1 < _gp.loc[mo_, "ci95_hi"] for mo_ in ("LR-ngram", "HMM")), "5.6 Portuguese GSD: intervals of LR-123 and the HMM include one")
_ml = XS.xs("mean log-odds change", level="quantity")
claim(_ml.loc["fictree-cs", "ci95_hi"] < 0 and all(_ml.loc[t_, "ci95_lo"] < 0 < _ml.loc[t_, "ci95_hi"] for t_ in ("pud-cs", "pud-espt", "gsd-espt", "gsd-es", "gsd-pt")),
      "5.6 mean log-odds change: excludes zero on FicTree only")
claim(_ml.loc["pud-cs minus pud-espt", "ci95_hi"] < 0, "5.6 the mean change for Czech on PUD differs from that for Spanish and Portuguese")
claim(XSD.loc[("fictree-cs", "mean log-odds change"), "ci95_hi"] < 0, "5.6 mean log-odds change on FicTree excludes zero with works as units")
_ov = XS.xs("override", level="quantity")
claim(_ov.loc["fictree-cs", "ci95_lo"] > 0 and _ov.loc["control-pair", "ci95_lo"] > 0 and _ov.loc["pud-cs", "ci95_lo"] < 0 < _ov.loc["pud-cs", "ci95_hi"],
      "5.6/6 override share: change excludes zero on FicTree and in the control, includes zero on Czech PUD")
claim(all(_ov.loc[t_, "ci95_lo"] < 0 < _ov.loc[t_, "ci95_hi"] for t_ in ("pud-espt", "gsd-espt")), "5.6 override share for Spanish and Portuguese does not change distinguishably")
_bo = XS.xs("both", level="quantity")
claim(all(_bo.loc[t_, "value"] > _ov.loc[t_, "value"] for t_ in ("pud-cs", "fictree-cs")), "5.6 most additional Czech errors fall on windows that both models miss")
claim(abs(_bo.loc["control-pair", "value"] - _ov.loc["control-pair", "value"]) < 0.3, "5.7 control: the override share rises about as much as the share that both miss")
for sub_ in ("pud-cs", "fictree-cs"):
    l_ = {fam_: [XF.loc[(sub_, mo_), "other"] - XF.loc[(sub_, mo_), "in_source"] for mo_ in mods_] for fam_, mods_ in (("aware", _AW5), ("free", _FR4))}
    claim(all(0.9 <= v_ <= 3.3 for vs_ in l_.values() for v_ in vs_), f"5.6 every model loses about as much in points on {sub_} (1 to 3 points)")
claim(int(EXJ["Caddsk@fictree-cs@aware@min"]) >= 95, "5.6 FicTree: practically all additional errors are windows assigned to Slovak")
claim(int(EXJ["Caddsk@pud-cs@gen@min"]) > int(EXJ["Caddsk@pud-cs@disc@max"]), "5.6 PUD: larger share of the additional errors goes to Slovak for the chains and the HMM")
_fw = pd.read_csv(os.path.join(C_RES, "fictree_by_work.csv"))
_fw = _fw[_fw.model.isin(_AW5)]
claim(_fw.work.nunique() == 8 and int(EXJ["Cfw@rest@max"]) <= 10 and int(EXJ["Cfw@top@min"]) >= 6, "5.6 FicTree by work: seven works up to 10 %, the eighth 6 % or more")
_nab = int((_fw.groupby("work").to_slovak.mean() > float(np.mean([XC.loc[("pud-cs", mo_), "in_source"] for mo_ in _AW5]))).sum())
claim(_nab >= 6 and {6: "six", 7: "seven", 8: "eight"}.get(_nab) == EXJ["Cfw@nabove"], "5.6 FicTree by work: the mean share is above the in-source mean in most works")
claim(all(abs(XC.loc[("fictree-cs", mo_), "other"] - XF.loc[("fictree-cs", mo_), "other"]) < 1e-4 for mo_ in ("MC1", "HMM")), "Table 11 caption: every error of MC1 and the HMM on FicTree is a window assigned to Slovak")
claim(abs(bc.loc["shuffle_hmm_lrunitfidf@main", "diff"]) < abs(bc.loc["shuffle_hmm_lrunitfidf@retuned", "diff"]) < 1 and bc.loc["shuffle_hmm_lrunitfidf@retuned", "diff"] < 0,
      "5.5 the HMM stays below LR-1 by less than one point on shuffled windows")
claim(bc.loc["shuffle_hmm_nb@retuned", "equivalent"], "5.5 HMM equivalent to naive Bayes on shuffled windows with the re-tuned floor")
# Sect. 5.7: control (third revision: at the level of the pair)
_rc = pd.read_csv(os.path.join(C_RES, "recall_by_language.csv"))
_rc = _rc[(_rc.setting == "main") & (_rc.condition == "len50")].set_index("model")
claim(not excl0(bc.loc["ctl_gen2@official-ref@sk"]), "5.7 MC1 against naive Bayes in Slovak recall (reference models): interval includes zero")
claim(bc.loc["ctl_gen2@official-ref@pair", "ci95_lo"] > 0, "5.7 MC1 gains on naive Bayes over the pair (reference models)")
claim(_rc.loc["MC1", "to_sister_cs"] < 0.5 * _rc.loc["NB", "to_sister_cs"] and abs(_rc.loc["MC1", "to_sister_sk"] - _rc.loc["NB", "to_sister_sk"]) < 5,
      "5.7 MC1 assigns far fewer Czech windows to Slovak than naive Bayes and about as many Slovak windows to Czech")
for ch_, di_ in (("MC1", "LR-12"), ("MC2", "LR-ngram")):
    claim(_rc.loc[ch_, "to_sister_sk"] > _rc.loc[di_, "to_sister_sk"] and _rc.loc[di_, "to_sister_cs"] > _rc.loc[ch_, "to_sister_cs"],
          f"5.7 direction of the confusions: {ch_} against {di_}")
claim(all(_rc.loc[mo_, "recall_sk"] - _rc.loc["NB", "recall_sk"] > 2.0 for mo_ in ("MC2", "LR-12", "LR-ngram")), "5.7 MC2, LR-12 and LR-123 gain on Slovak")
claim(not excl0(bc.loc["ctl_hmmnb@official-ref@sk"]) and bc.loc["ctl_hmmnb@official@sk", "ci95_lo"] > 0,
      "5.7 HMM against naive Bayes in Slovak recall: includes zero for the reference models, excludes it for the control models")
_pf = cpl[cpl.quantity == "error factor"].set_index("model")
_AWm, _FRm = ["MC1", "LR-12", "MC2", "LR-ngram", "HMM"], ["NB", "LR-uni", "LR-uni-tfidf", "MLP-uni"]
claim(_pf.loc[_AWm, "value"].min() > _pf.loc[_FRm, "value"].max(), "5.7 pair-level error factors: every order-aware model above every order-free model")
claim((_pf.loc[_AWm + _FRm, "ci95_lo"] > 1).all(), "5.7 pair-level error factors: all nine intervals exclude one")
_O4 = ["gen2", "disc2", "gen3", "disc3"]
claim(all(cpg.loc[(g_, "pts"), "ci95_lo"] < 0 < cpg.loc[(g_, "pts"), "ci95_hi"] for g_ in _O4), "5.7 pair: the four changes in points include zero")
claim(all(cpg.loc[(g_, "lor"), "ci95_lo"] > 0 for g_ in _O4), "5.7 pair: the four log-odds changes exclude zero and are positive")
claim(all(cpg.loc[(g_, "lor"), "p_holm_family"] < 0.05 for g_ in _O4), "5.7 pair: the four log-odds changes remain below 0.05 after Holm within the four")
_hf = pd.read_csv(os.path.join(C_RES, "control_holm_families.csv")).set_index(["family", "contrast"]).p_holm
for fam_, keep_ in (("pair4", {"gen2", "disc2", "gen3", "disc3"}), ("pair6", {"gen2", "gen3"}), ("order12", {"gen2", "gen3"}), ("table18", {"gen3"})):
    claim({g_ for g_ in _O4 if _hf[(fam_, g_)] < 0.05} == keep_, f"5.7 Holm within the family {fam_}: the changes that remain are {sorted(keep_)}")
_cpd = pd.read_csv(os.path.join(C_RES, "control_pair_docs.csv")).set_index(["quantity", "name"])
claim(all(_cpd.loc[("change of the log-odds difference", g_), "ci95_lo"] > 0 for g_ in _O4), "5.7 pair: the four log-odds changes exclude zero with documents as units on the held-out side")
claim(all(_cpd.loc[("error factor", mo_), "ci95_lo"] > 1 for mo_ in _AWm + _FRm), "5.7 pair: the nine error factors exclude one with documents as units on the held-out side")
# round 5: the two results at a threshold, the units of the document-level check, the families named in the Discussion
_mc = pd.read_csv(os.path.join(C_RES, "mc_error.csv"), dtype={"generator": str}).set_index("generator")
_mg = _mc.drop(index=["article", "pooled"])
claim(len(_mg) == 30 and int(_mc.loc["pooled", "replicates"]) == 600000, "5.7 Monte-Carlo check: 30 generators and 600,000 pooled replicates")
for g_ in ("disc2", "disc3"):
    claim(_mg[f"p_holm_{g_}"].min() < 0.05 <= _mg[f"p_holm_{g_}"].max() and _mc.loc["pooled", f"p_holm_{g_}"] < 0.05,
          f"5.7 the adjusted p-value of {g_} lies at the threshold: its range over the generators holds 0.05, the pooled value is below")
    claim(EXJ[f"Cmc@pair4@{g_}@min"] == EXJ["Cmc@pair4@disc2@min"] and EXJ[f"Cmc@pair4@{g_}@max"] == EXJ["Cmc@pair4@disc2@max"]
          and EXJ[f"Cmc@pair4@{g_}@nabove"] == EXJ["Cmc@pair4@disc2@nabove"],
          "5.7 the two discriminative changes share the range and the count that the text gives once")
claim(all(abs(_mc.loc["article", f"p_holm_{g_}"] - cpg.loc[(g_, "lor"), "p_holm_family"]) < 1e-12 for g_ in _O4),
      "5.7 the Monte-Carlo check reproduces the adjusted p-values of the article from the article's replicates")
claim(all(_mg[f"p_holm_{g_}"].max() < 0.05 for g_ in ("gen2", "gen3")), "5.7 the two changes against naive Bayes stay below 0.05 for every generator")
_hp = _xl.loc[("pud-cs", "hmm")]
claim(abs(_mc.loc["article", "hmm_pud_cs_hi"] - _hp.ci95_hi) < 1e-9 and abs(_hp.ci95_hi) < 0.01 and _mg.hmm_pud_cs_hi.min() < 0 < _mg.hmm_pud_cs_hi.max()
      and 0 < int((_mg.hmm_pud_cs_hi < 0).sum()) < len(_mg), "5.6 the interval of the HMM on Czech PUD ends at zero: on either side of it over the generators")
claim(int(EXJ["Cndocs@ctrl-held@cs"]) == int(have_macro("Cctld@cs@helddocs")) and int(EXJ["Cndocs@ctrl-held@sk"]) < int(have_macro("Cctld@sk@helddocs")),
      "5.7 units of the document-level check: every held-out Czech document, and fewer Slovak texts than were held out")
claim(EXJ["Cctlfam@pair6@nsig"] == EXJ["Cctlfam@order12@nsig"] == "two" and EXJ["Cctlfam@table18@nsig"] == "one" and EXJ["Cctlfam@table18@n"] == "18"
      and EXJ["Cctlfam@pair6@n"] == "6" and EXJ["Cctlfam@order12@n"] == "12",
      "Discussion: two changes remain in the families of six and of twelve changes and one in the family of all 18")
claim(all(pd.notna(_cpd.loc[("change of the log-odds difference", g_), "p_holm_family"]) for g_ in _O4), "5.7 documents as units: the four adjusted values exist")
_cz = pd.read_csv(os.path.join(C_RES, "control_error_ratio.csv"))
_cz = _cz[(_cz.test_set == "held") & (_cz.language == "cs")].set_index("model").ratio
claim(_cz[_AWm].min() > 1 and _cz[_FRm].min() > 1, "5.7 Czech: the official windows are not easier than the held-out documents for any learned model")
_xr = XS.xs("error-factor ratio", level="quantity")
claim(_xr.loc["control-pair", "ci95_lo"] > 1 and _xr.loc["fictree-cs", "ci95_lo"] > 1, "5.6/5.7 ratio of the geometric-mean error factors excludes one in the control and on FicTree")
for g_ in ("para2", "para3"):
    claim(not bc.loc[f"ctl_{g_}@official@pair", "equivalent"] and not bc.loc[f"ctl_{g_}@official-ref@pair", "equivalent"],
          f"5.7 paradigms not equivalent within one point over the pair on the official windows: {g_}")
    claim(bc.loc[f"ctl_{g_}@held@pair@block", "equivalent"], f"5.7 paradigms equivalent within one point over the pair on the held-out documents: {g_}")
    for t_ in ("official@pair", "official-ref@pair", "held@pair@block"):
        claim(abs(bc.loc[f"ctl_{g_}@{t_}", "diff"]) < 1 and not excl0(bc.loc[f"ctl_{g_}@{t_}"]), f"5.7 paradigm difference over the pair below one point and not distinguishable from zero: {g_} {t_}")
# Sect. 6: each order-aware model against the unigram model of its paradigm, and the exceptions at the level of one language
claim((xlb.gain_other > 0).all() and (xlb.gain_in_source > 0).all(), "6 every gain from order is positive on every other test set and in-source")
claim(all(cpg.loc[(g_, "pts"), c_] > 0 for g_ in _O4 for c_ in ("gain_official", "gain_held", "gain_official_ref")), "6 every gain from order is positive over the Czech/Slovak pair")
claim(bc.loc["ctl_hmmnb@official-ref@pair", "ci95_lo"] > 0 and bc.loc["ctl_hmmnb@official@pair", "diff"] > 0 and bc.loc["ctl_hmmnb@held@pair@block", "diff"] > 0,
      "6 the HMM is more accurate than naive Bayes over the Czech/Slovak pair")
claim(not excl0(bc.loc["ctl_gen2@official-ref@sk"]) and not excl0(bc.loc["ctl_hmmnb@official-ref@sk"]) and bc.loc["ctl_hmmnb@official@sk", "ci95_lo"] > 0,
      "6 Slovak recall of MC1 and of the reference HMM does not exceed that of naive Bayes; the HMM of the control models does")
claim(EXJ["Cctlnpos@held@sk@lor"] == "four", "5.7 all four log-odds gains on Slovak larger on held-out documents")
claim(EXJ["Cctlholm@lang@nexcl"] == "three" and EXJ["Cctlholm@lang@nsig"] == "two", "5.7 language level: three changes exclude zero, two remain after Holm within the eight")
claim(csc.loc[("held", "sk", "gen2", "pts"), "ci95_lo"] > 0, "5.7 the gain of MC1 over naive Bayes on Slovak is larger on held-out documents (points)")
claim(EXJ["Cctlnexcl@held@cs@lor"] == "none", "5.7 Czech: no interval of a change excludes zero")
for g_ in ("para2", "para3"):
    r_ = csc.loc[("held", "sk", g_, "pts")]
    claim(r_.off_lo > 0, f"5.7 discriminative model has the higher Slovak recall on the official windows: {g_}")
    claim(csc.loc[("held", "cs", g_, "pts"), "off_hi"] < 0, f"5.7 discriminative model has the lower Czech recall on the official windows: {g_}")
    for sc_ in ("pts", "lor"):
        claim(cpg.loc[(g_, sc_), "ci95_lo"] < 0 < cpg.loc[(g_, sc_), "ci95_hi"], f"5.7 pair: the change of the paradigm difference includes zero: {g_} {sc_}")
    claim(abs(cpg.loc[(g_, "pts"), "gain_official"]) < 1 and abs(cpg.loc[(g_, "pts"), "gain_held"]) < 1, f"5.7 pair: paradigm difference below one point on both test sets: {g_}")
_cw = pd.read_csv(os.path.join(C_RES, "control_error_ratio.csv"))
_cw = _cw[(_cw.test_set == "work") & (_cw.language == "sk")].set_index("model").ratio
claim(_cw[_AWm].min() > _cw[_FRm].max(), "5.7 Slovak error factors relative to the held-out works: every order-aware model above every order-free model")
claim(all(EM_EARLY[S_] == 0 for S_ in (16, 32, 64)) and EM_EARLY[2] > 0 and EM_EARLY[4] > 0 and EM_EARLY[8] > 0, "4 early stopping of EM: 2, 4 and 8 states only")
# Sect. 5.8: latent order
claim(bc.loc["hmm_mc1@len50", "p_holm"] >= 0.05, "5.8 HMM against MC1 at 50 characters does not survive the Holm adjustment")
if "hmm128_hmm64@len50" in bc.index:
    claim(bc.loc["hmm128_hmm64@len50", "ci95_lo"] > 0, "5.8 128 states more accurate than 64")
    claim(bc.loc["hmm128_mc2@len50", "equivalent"], "5.8 the 128-state HMM is equivalent to MC2 within one point")
else:
    claim(False, "5.8 the 128-state contrast is missing")
claim(EXJ.get("Cchaineqd@len50@worst") == "nb", "5.8 the chain-initialised HMM loses most on Bokmaal")
claim(bc.loc["hmmchaineq_mc1@len50", "diff"] < 0 and bc.loc["hmmchaineq_mc1@nodiac50", "diff"] < 0, "5.8 chain-initialised HMM below MC1 after EM")
claim(bc.loc["hmm32_mc1@nodiac50", "p_holm"] >= 0.05, "5.8 32-state HMM against MC1 on stripped windows not distinguishable after Holm")
claim(EXJ["Cseed@hmm32_mc1@nodiac50@npos"] in ("1", "2"), "5.8 sign of the 32-state difference changes over the seeds")
claim(bc.loc["hmm_mc1@nodiac50", "ci95_lo"] > 0, "5.8 64-state HMM more accurate than MC1 on stripped windows")
claim(bc.loc["mc2_hmm64@len50", "ci95_lo"] > 0 and bc.loc["mc2_hmm64@nodiac50", "ci95_lo"] > 0, "5.8 MC2 more accurate than the 64-state HMM")
# Sect. 6: paradigm under shift
claim(bc.loc["paradigm_uni_shift@nodiac50", "ci95_hi"] < 0 and bc.loc["paradigm_bi_shift@nodiac50", "ci95_hi"] < 0, "6 generative models ahead under the diacritic shift (unigram, bigram)")
claim(not excl0(bc.loc["paradigm_tri_shift@nodiac50"]), "6 trigram models do not differ clearly under the diacritic shift")
claim(bc.loc["paradigm_bi@nodiac50", "diff"] > 0 and bc.loc["paradigm_tri@nodiac50", "diff"] > 0, "6 discriminative models lead on stripped windows after retraining")
if CHK:
    print("STATEMENTS NOT SUPPORTED BY THE NUMBERS:")
    for c_ in CHK:
        print("  -", c_)
assert not CHK or os.environ.get("LID_ALLOW_PARTIAL") == "1", f"{len(CHK)} statements of the text are not supported: {CHK}"
assert not PARTIAL or os.environ.get("LID_ALLOW_PARTIAL") == "1", f"HMM variants without three seeds: {PARTIAL}"
if PARTIAL:
    print("TEST RUN, variants without three seeds:", PARTIAL)

# ------------------------------------------------------------------ write macros
hdr = ["% generated by code/lid_revision_report.py from the saved predictions and results/*; do not edit by hand",
       "% a result macro that is not defined stops the compilation instead of printing nothing",
       "\\newcommand{\\Cget}[1]{\\ifcsname #1\\endcsname\\csname #1\\endcsname\\else"
       "\\PackageError{results}{Undefined result macro #1}{Rerun code/lid_revision_report.py}\\fi}",
       "\\newcommand{\\Cx}[1]{\\Cget{#1}}",
       "\\newcommand{\\Cacc}[2]{\\Cget{Cacc@#1@#2}}",
       "\\newcommand{\\Csd}[2]{\\Cget{Csd@#1@#2}}",
       "\\newcommand{\\Cwp}[2]{\\Cget{Cwp@#1@#2}}",
       "\\newcommand{\\CI}[1]{\\Cget{Cb@#1@diff} [\\Cget{Cb@#1@lo}, \\Cget{Cb@#1@hi}]}",
       "\\newcommand{\\CIr}[1]{\\Cget{Cb@#1@rer}\\,\\% [\\Cget{Cb@#1@rerlo}, \\Cget{Cb@#1@rerhi}]}",
       "\\newcommand{\\CIl}[1]{\\Cget{Cb@#1@lor} [\\Cget{Cb@#1@lorlo}, \\Cget{Cb@#1@lorhi}]}",
       "\\newcommand{\\Cd}[1]{\\Cget{Cb@#1@diff}}",
       "\\newcommand{\\Cph}[1]{\\Cget{Cb@#1@pholm}}",
       "\\newcommand{\\Cntrain}{\\Cget{Cntrain}}", "\\newcommand{\\Cnval}{\\Cget{Cnval}}",
       "\\newcommand{\\Cntest}{\\Cget{Cntest}}", "\\newcommand{\\Cntestall}{\\Cget{Cntestall}}"]
with open(os.path.join(C_MS, "results_macros.tex"), "w") as fh:
    fh.write("\n".join(hdr + sorted(set(mac))) + "\n")
print("macros:", len(set(mac)), "| runs:", len(runs))
