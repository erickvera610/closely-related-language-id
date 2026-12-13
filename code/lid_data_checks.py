"""Descriptive checks of the source data for Paper C (first revision).

For every language and split: sentences, characters, four-sentence blocks and
candidate windows (L = 20, 50, 100; at most four per block), and how many
sentences of the validation and test files also occur, after the same cleaning
(lowercasing, letters only), in the training file of the same treebank. Also
counts the sentences of the other test treebanks (PUD, GSD, FicTree) that occur
in the training file of the study treebank of the same language.
Writes results/data_checks.csv, manuscript/table_data.tex and adds numbers to
results/extra_macros_data.json.
"""
import json
import os
import sys

import pandas as pd

CODE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_C_DIR"], "code")
sys.path.insert(0, CODE)
import lid_data as LD  # noqa: E402

W = os.environ["CS_WORKDIR"]
UD = os.path.join(W, ".cache", "data", "ud")
UDX = os.path.join(W, ".cache", "data", "ud_extra")
C_RES = os.path.join(os.path.dirname(CODE), "results")
C_MS = os.path.join(os.path.dirname(CODE), "manuscript")
NAMES = {"es": "Spanish", "pt": "Portuguese", "cs": "Czech", "sk": "Slovak", "da": "Danish", "nb": "Norwegian Bokm{\\aa}l"}
TBS = {"es": "AnCora", "pt": "Bosque", "cs": "CAC", "sk": "SNK", "da": "DDT", "nb": "Bokm{\\aa}l"}
rows, ex = [], {}
blocks = LD.load_blocks(UD)
for lang in LD.LANGS:
    sents = {split: LD.read_sentences(os.path.join(UD, lang, f"{LD.TREEBANKS[lang]}-ud-{ud}.conllu"))
             for split, ud in LD.SPLITS.items()}
    train_clean = {LD.clean_text(s) for s in sents["train"]}
    for split in LD.SPLITS:
        clean = [LD.clean_text(s) for s in sents[split]]
        row = {"lang": lang, "split": split, "sentences": len(sents[split]),
               "characters": sum(len(s) for s in sents[split]), "blocks": len(blocks[lang][split])}
        for L in (20, 50, 100):
            row[f"windows_L{L}"] = LD.availability({lang: blocks[lang]}, L)[(lang, split)] if False else \
                len(LD.candidate_windows(blocks[lang][split], L, LD.CAP_PER_BLOCK, __import__("random").Random(0)))
        if split != "train":
            dup = [c for c in clean if c in train_clean]
            row["in_train"] = len(dup)
            row["in_train_20plus"] = sum(len(c) >= 20 for c in dup)
        rows.append(row)
# other test treebanks against the study treebank's training file
XS = {"es_pud": "es", "pt_pud": "pt", "cs_pud": "cs", "es_gsd": "es", "pt_gsd": "pt", "cs_fictree": "cs"}
for tb, lang in XS.items():
    sents = LD.read_sentences(os.path.join(UDX, tb, f"{tb}-ud-test.conllu"))
    train_clean = {LD.clean_text(s) for s in LD.read_sentences(
        os.path.join(UD, lang, f"{LD.TREEBANKS[lang]}-ud-train.conllu"))}
    clean = [LD.clean_text(s) for s in sents]
    dup = [c for c in clean if c in train_clean]
    rows.append({"lang": lang, "split": f"other:{tb}", "sentences": len(sents), "characters": sum(len(s) for s in sents),
                 "in_train": len(dup), "in_train_20plus": sum(len(c) >= 20 for c in dup)})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(C_RES, "data_checks.csv"), index=False)


def th(x):
    return f"{int(x):,}".replace(",", "{,}")


L = ["\\begin{tabular}{@{}llrrrrrrr@{}}", "\\toprule",
     " & & \\multicolumn{3}{c}{Sentences} & \\multicolumn{3}{c}{Blocks} & Test windows \\\\",
     "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
     "Language & Treebank & train & val. & test & train & val. & test & ($L=100$) \\\\", "\\midrule"]
for lang in LD.LANGS:
    g = df[df.lang == lang].set_index("split")
    L.append(f"{NAMES[lang]} & {TBS[lang]} & " + " & ".join(th(g.loc[s, 'sentences']) for s in ("train", "val", "test"))
             + " & " + " & ".join(th(g.loc[s, 'blocks']) for s in ("train", "val", "test"))
             + f" & {th(g.loc['test', 'windows_L100'])} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(C_MS, "table_data.tex"), "w").write("\n".join(L) + "\n")
main = df[df.split.isin(["val", "test"])]
ex["Cdupall"] = th(main.in_train.sum())
ex["Cdup20"] = th(main.in_train_20plus.sum())
ex["Cdupsents"] = th(main.sentences.sum())
ex["Cdupshare"] = f"{100 * main.in_train.sum() / main.sentences.sum():.1f}"
oth = df[df.split.str.startswith("other:")]
for _, r in oth.iterrows():
    ex[f"Cxdup@{r.split.split(':')[1]}"] = th(r.in_train)
    ex[f"Cxsents@{r.split.split(':')[1]}"] = th(r.sentences)
json.dump(ex, open(os.path.join(C_RES, "extra_macros_data.json"), "w"), indent=1)
pd.set_option("display.width", 200)
print(df.to_string())
print(ex)
