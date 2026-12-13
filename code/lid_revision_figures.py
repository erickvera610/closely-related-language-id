"""Figures of the revised Paper C. Exec at the top level of a cell after the
figure-style helpers are loaded and lid_revision_report.py has run in the same
namespace (it defines runs, summ, SHOW, LD).
Writes figures/fig_length.png, figures/fig_channels.png and figures/fig_pairs.png
(and copies them into manuscript/).
"""
import os
import shutil

import matplotlib.pyplot as plt
import numpy as np

if "summ" not in globals():  # stand-alone use: build the tables and macros first (defines runs, summ, SHOW, C_MS)
    exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lid_revision_report.py")).read())
if "apply_figure_style" not in globals():
    # Stand-alone use. The figures of the article were drawn with a styling helper of the authoring
    # environment; these settings reproduce its sizes, open frame and resolution with plain matplotlib,
    # so fonts and spacing can differ slightly from the published figures.
    def apply_figure_style(sizes=(9, 8, 7), **_):
        plt.rcParams.update({"font.size": sizes[0], "axes.labelsize": sizes[0], "axes.titlesize": sizes[0],
                             "legend.fontsize": sizes[1], "xtick.labelsize": sizes[2], "ytick.labelsize": sizes[2],
                             "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                             "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})

    def render_check(fig, **_):
        return {}

C_FIG = os.path.join(os.path.dirname(C_MS), "figures")  # noqa: F821
os.makedirs(C_FIG, exist_ok=True)
apply_figure_style(sizes=(9, 8, 7))  # noqa: F821  (helpers loaded by the calling cell)

FREE_F = ["NB", "LR-uni-tfidf"]
AWARE_F = ["MC1", "LR-12", "MC2", "LR-ngram", "HMM"]
COL = {"NB": "#E69F00", "LR-uni-tfidf": "#B07A00", "LR-uni": "#F0C060", "MLP-uni": "#8C6D1F",
       "MC1": "#CC79A7", "LR-12": "#9A3D7A", "MC2": "#56B4E9", "LR-ngram": "#0072B2", "HMM": "#D55E00",
       "OL-closed": "#000000"}
MARK = {"NB": "o", "LR-uni-tfidf": "s", "LR-uni": "^", "MLP-uni": "v", "MC1": "o", "LR-12": "s", "MC2": "o",
        "LR-ngram": "s", "HMM": "D", "OL-closed": "X"}
LBL = {k: SHOW[k] for k in COL}  # noqa: F821
LBL["HMM"] = "HMM"
LBL["OL-closed"] = "OpenLID-v3"


def acc_seeds(setting, train, test, model):
    r = runs[(runs.setting == setting) & (runs.train_cond == train) & (runs.test_set == test) & (runs.model == model)]  # noqa: F821
    return 100 * r.sort_values("seed").accuracy.values


def save(fig, name, final_w):
    path = os.path.join(C_FIG, name)
    fig.savefig(path)
    found = render_check(fig, final_width_in=final_w, min_pt=7)  # noqa: F821
    print(name, "layout check:", {k: v for k, v in found.items() if v} or "nothing found")
    plt.close(fig)
    shutil.copy(path, os.path.join(C_MS, name))  # noqa: F821
    return path


# ---------------------------------------------------------------- Figure 1: length
# Methods: fig_length.png
# 1. Test accuracy (%) on clean windows of 20, 50 and 100 characters, 400 test windows per language, three seeds.
# 2. Left: retrained setting, every model trained on windows of the tested length; right: length control,
#    every model trained on 50-character windows and tested on the three lengths.
# 3. Lines join the means over the seeds; small points are the seeds, offset horizontally per model.
# 4. Dashed lines: order-free models; solid: order-aware models; dotted black: OpenLID-v3 restricted to the
#    six labels, applied without retraining (left panel only).
lens = [20, 50, 100]
conds = ["len20", "len50", "len100"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9), sharey=True)
models = FREE_F + AWARE_F
for ax, setting in zip(axes, ["main", "lenctrl"]):
    for k, mo in enumerate(models + (["OL-closed"] if setting == "main" else [])):
        off = 1 + 0.018 * (k - (len(models) - 1) / 2)
        means = []
        for c, L in zip(conds, lens):
            if setting == "main":
                pts = acc_seeds("main", c, c, mo)
            else:
                pts = acc_seeds("lenctrl", "len50", c, mo)
            means.append(pts.mean() if len(pts) else np.nan)
            ax.scatter(np.full(len(pts), L * off), pts, s=5, color=COL[mo], alpha=0.45, linewidths=0, zorder=2)
        ls = "--" if mo in FREE_F else (":" if mo == "OL-closed" else "-")
        ax.plot(np.array(lens) * off, means, ls=ls, marker=MARK[mo], ms=3.5, color=COL[mo], lw=1.3, zorder=3,
                label=LBL[mo], mfc="white" if mo in ("NB", "MC1", "MC2") else COL[mo])
    ax.set_xscale("log")
    ax.set_xticks(lens)
    ax.set_xticklabels([str(L) for L in lens])
    ax.minorticks_off()
    ax.set_xlim(17, 118)
    ax.set_xlabel("Test window length (characters)")
axes[0].set_title("Trained at the tested length")
axes[1].set_title("Trained on 50-character windows")
axes[0].set_ylabel("Test accuracy (%)")
# one legend for both panels, below them (it lists the left panel's lines, which include OpenLID-v3)
h_, l_ = axes[0].get_legend_handles_labels()
fig.subplots_adjust(wspace=0.06, bottom=0.30)
fig.legend(h_, l_, loc="lower center", ncol=4, frameon=False, handlelength=2.2, columnspacing=1.4,
           bbox_to_anchor=(0.5, 0.0))
save(fig, "fig_length.png", 7.2)

# ---------------------------------------------------------------- Figure 2: channels
# Methods: fig_channels.png
# 1. Test accuracy (%) at 50 characters on clean windows, after stripping diacritics, after the
#    transliteration variant and after shuffling the characters inside every window; each change is applied
#    to training, validation and test windows and every model is retrained (OpenLID-v3: not retrained).
# 2. Large markers: means over three seeds; small points: the seeds. Models are offset within each condition.
# 3. Shuffling leaves unigram counts unchanged, so the order-free models are unaffected by construction.
conds = ["len50", "nodiac50", "translit50", "shuffle50"]
xt = ["clean", "stripped", "translit.", "shuffled"]
groups = [(["NB", "LR-uni", "LR-uni-tfidf", "MLP-uni"], "Order-free models"),
          (AWARE_F, "Order-aware models"), (["OL-closed"], "OpenLID-v3, not retrained")]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=True, gridspec_kw={"width_ratios": [4, 5, 1.6]})
for ax, (mods, title) in zip(axes, groups):
    for k, mo in enumerate(mods):
        dx = 0.13 * (k - (len(mods) - 1) / 2) if len(mods) > 1 else 0.0
        for j, c in enumerate(conds):
            pts = acc_seeds("main", c, c, mo)
            if not len(pts):
                continue
            ax.scatter(np.full(len(pts), j + dx), pts, s=5, color=COL[mo], alpha=0.45, linewidths=0, zorder=2)
            ax.scatter([j + dx], [pts.mean()], s=22, marker=MARK[mo], edgecolors=COL[mo], linewidths=1.0, zorder=3,
                       facecolors="white" if mo in ("NB", "MC1", "MC2") else COL[mo],
                       label=LBL[mo] if j == 0 else None)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(xt, rotation=0 if len(mods) > 1 else 90)
    ax.set_xlim(-0.6, len(conds) - 0.4)
    ax.set_title(title)
    if len(mods) > 1:
        ax.legend(loc="lower left", frameon=False, handletextpad=0.2, borderaxespad=0.2)
axes[0].set_ylabel("Test accuracy, 50 characters (%)")
axes[0].set_ylim(30, 100)
fig.subplots_adjust(wspace=0.08)
save(fig, "fig_channels.png", 7.2)

# ---------------------------------------------------------------- Figure 3: pairs
# Methods: fig_pairs.png
# 1. For each language pair, the share of its test windows (400 per language, 800 per pair) that the six-way
#    classifier assigns to the correct language, averaged over three seeds; retrained setting at 50 characters.
# 2. Columns: clean windows, stripped, transliterated and shuffled windows.
# 3. Cell text gives the percentage; the colour scale runs from 50 % to 100 %.
pmods = ["NB", "LR-uni-tfidf", "MC1", "LR-12", "MC2", "LR-ngram", "HMM"]
cols_order = [(c, p) for c in conds for p in ["es-pt", "cs-sk", "da-nb"]]
mat = np.full((len(pmods), len(cols_order)), np.nan)
for i, mo in enumerate(pmods):
    for j, (c, p) in enumerate(cols_order):
        r = summ[(summ.setting == "main") & (summ.train_cond == c) & (summ.test_set == c) & (summ.model == mo)]  # noqa: F821
        if len(r):
            mat[i, j] = 100 * r[f"pair_{p}"].iloc[0]
fig, ax = plt.subplots(figsize=(7.2, 3.0))
im = ax.imshow(mat, cmap="viridis", vmin=50, vmax=100, aspect="auto")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        if np.isfinite(mat[i, j]):
            ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if mat[i, j] < 80 else "black")
ax.set_yticks(range(len(pmods)))
ax.set_yticklabels([LBL[mo] for mo in pmods])
ax.set_xticks(range(len(cols_order)))
ax.set_xticklabels([p for _, p in cols_order])
for k, lab in enumerate(xt):
    ax.text(3 * k + 1, -0.8, lab, ha="center", va="bottom", fontsize=8)
for k in (2.5, 5.5, 8.5):
    ax.axvline(k, color="white", lw=2)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.set_label("Within-pair accuracy (%)")
cb.set_ticks([50, 75, 100])
fig.subplots_adjust(top=0.86)
save(fig, "fig_pairs.png", 7.2)
