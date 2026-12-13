"""Composition of the official splits of the treebanks (second revision of Paper C).

For every study treebank and split, and for the test files of the other
treebanks, this script counts sentences, four-sentence blocks, documents (where
the files mark them) and the sources or genres that the sentence and document
identifiers encode (lid_data.read_sentences_meta), and the share of each source
among the candidate 50-character windows. It also reports, for the test windows
of the reference setting, how many documents they come from.
Writes results/split_composition.csv, results/extra_macros_splits.json and
manuscript/table_splits.tex.
"""
import collections
import json
import os
import random
import sys

import pandas as pd

CODE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_C_DIR"], "code")
sys.path.insert(0, CODE)
import lid_data as LD  # noqa: E402
import lid_experiments as LE  # noqa: E402

W = os.environ["CS_WORKDIR"]
UD = os.path.join(W, ".cache", "data", "ud")
UDX = os.path.join(W, ".cache", "data", "ud_extra")
ROOT = os.path.dirname(CODE)
C_RES, C_MS = os.path.join(ROOT, "results"), os.path.join(ROOT, "manuscript")
XTRA = {"es_pud": "es", "pt_pud": "pt", "cs_pud": "cs", "es_gsd": "es", "pt_gsd": "pt", "cs_fictree": "cs"}
NAMES = {"es_ancora": "AnCora (es)", "pt_bosque": "Bosque (pt)", "cs_cac": "CAC (cs)", "sk_snk": "SNK (sk)",
         "da_ddt": "DDT (da)", "no_bokmaal": "Bokm{\\aa}l (nb)", "es_pud": "PUD (es)", "pt_pud": "PUD (pt)",
         "cs_pud": "PUD (cs)", "es_gsd": "GSD (es)", "pt_gsd": "GSD (pt)", "cs_fictree": "FicTree (cs)"}
SRC_NAMES = {("cs_cac", "a"): "administrative", ("cs_cac", "n"): "newspapers", ("cs_cac", "s"): "scientific",
             ("pt_bosque", "CF"): "CETENFolha", ("pt_bosque", "CP"): "CETEMP{\\'u}blico",
             ("es_pud", "n"): "news", ("es_pud", "w"): "Wikipedia", ("pt_pud", "n"): "news", ("pt_pud", "w"): "Wikipedia",
             ("cs_pud", "n"): "news", ("cs_pud", "w"): "Wikipedia"}

rows, files = [], []
for lang in LD.LANGS:
    tb = LD.TREEBANKS[lang]
    for split, uds in LD.SPLITS.items():
        files.append((tb, split, os.path.join(UD, lang, f"{tb}-ud-{uds}.conllu")))
for tb in XTRA:
    files.append((tb, "test", os.path.join(UDX, tb, f"{tb}-ud-test.conllu")))
comp = {}
for tb, split, path in files:
    meta = LD.read_sentences_meta(path)
    blocks, docs, sources = LD.make_blocks_meta(meta)
    cands = LD.candidate_windows(blocks, 50, LD.CAP_PER_BLOCK, random.Random(0))
    cw = collections.Counter(sources[b] for b, _ in cands)
    n_par = sum(1 for line in open(path, encoding="utf8") if line.startswith("# newpar"))
    sent_by_src = collections.Counter(m["source"] for m in meta)
    docs_by_src = collections.defaultdict(set)
    for m in meta:
        docs_by_src[m["source"]].add(m["doc"])
    n_docs = len({m["doc"] for m in meta}) if meta[0]["doc"] is not None else None
    comp[(tb, split)] = {"sentences": len(meta), "blocks": len(blocks), "documents": n_docs, "paragraph_marks": n_par,
                         "sent_by_src": sent_by_src, "cand": len(cands), "cand_by_src": cw}
    for src, n in sorted(sent_by_src.items(), key=lambda kv: -kv[1]):
        rows.append({"treebank": tb, "split": split, "source": src if src is not None else "(not marked)", "sentences": n,
                     "documents": len(docs_by_src[src]) if n_docs is not None else None,
                     "candidate_windows_50": cw.get(src, 0), "split_sentences": len(meta), "split_blocks": len(blocks),
                     "split_documents": n_docs, "split_paragraph_marks": n_par, "split_candidate_windows_50": len(cands)})
pd.DataFrame(rows).to_csv(os.path.join(C_RES, "split_composition.csv"), index=False)

# documents behind the test windows of the reference setting (three seeds)
blocks_all = LD.load_blocks(UD)
docs_of = {}
for lang in LD.LANGS:
    tb = LD.TREEBANKS[lang]
    _, d, _ = LD.make_blocks_meta(LD.read_sentences_meta(os.path.join(UD, lang, f"{tb}-ud-test.conllu")))
    docs_of[lang] = d
used = collections.defaultdict(set)
for seed in (0, 1, 2):
    te = LE.get_sets(blocks_all, 50, "clean", seed)["test"]
    for lang, b in zip(te.labels, te.blocks):
        used[lang].add(docs_of[lang][b])

ex = {}


def n_(x):
    return f"{int(x):,}".replace(",", "{,}")


for (tb, split), c in comp.items():
    ex[f"Csp@{tb}@{split}@sents"] = n_(c["sentences"])
    ex[f"Csp@{tb}@{split}@blocks"] = n_(c["blocks"])
    ex[f"Csp@{tb}@{split}@docs"] = n_(c["documents"]) if c["documents"] is not None else "n/a"
    for src, n in c["sent_by_src"].items():
        if src is not None:
            ex[f"Csp@{tb}@{split}@src@{src}"] = n_(n)
for lang in LD.LANGS:
    if docs_of[lang][0] is not None:
        ex[f"Csp@testdocs@{lang}"] = n_(len(used[lang]))
snk = comp[("sk_snk", "train")]
lit = sum(snk["sent_by_src"][w] for w in LD.SNK_WORKS)
ex["Csnklitshare"] = f"{100 * lit / snk['sentences']:.0f}"
ex["Csnklitwinshare"] = f"{100 * sum(snk['cand_by_src'][w] for w in LD.SNK_WORKS) / snk['cand']:.0f}"
ex["Csnktrainsources"] = str(len(snk["sent_by_src"]))
ex["Csnktrainwiki"] = str(sum(n for s, n in snk["sent_by_src"].items() if s.startswith("wikipedia")))
ex["Csnkdevwiki"] = n_(sum(n for s, n in comp[("sk_snk", "val")]["sent_by_src"].items() if s.startswith("wikipedia")))
ex["Csnkdevsme"] = n_(comp[("sk_snk", "val")]["sent_by_src"]["sme"])
ex["Csnktestwiki"] = n_(sum(n for s, n in comp[("sk_snk", "test")]["sent_by_src"].items() if s.startswith("wikipedia")))
assert ex["Csnktrainwiki"] == "0" and ex["Csnktestwiki"] == ex["Csp@sk_snk@test@sents"]
ex["Csnktrainsme"] = n_(snk["sent_by_src"]["sme"])
ex["Csentlen@sk"] = f"{sum(len(m['text']) for m in LD.read_sentences_meta(os.path.join(UD, 'sk', 'sk_snk-ud-train.conllu'))) / snk['sentences']:.0f}"
ex["Csentlen@cs"] = f"{sum(len(m['text']) for m in LD.read_sentences_meta(os.path.join(UD, 'cs', 'cs_cac-ud-train.conllu'))) / comp[('cs_cac', 'train')]['sentences']:.0f}"
json.dump(ex, open(os.path.join(C_RES, "extra_macros_splits.json"), "w"), indent=1)

# LaTeX table: one row per treebank and split
SPLIT = {"train": "train", "val": "dev", "test": "test"}


def describe(tb, split, c):
    s = c["sent_by_src"]
    if tb == "sk_snk":
        if split == "train":
            top = ", ".join(f"\\textit{{{w}}} {n_(s[w])}" for w in LD.SNK_WORKS)
            rest = c["sentences"] - sum(s[w] for w in LD.SNK_WORKS)
            return f"{top}; {len(s) - 4} other sources {n_(rest)} (newspaper \\textit{{sme}}: {s['sme']}); no Wikipedia text"
        wiki = sum(n for k, n in s.items() if k.startswith("wikipedia"))
        return f"Wikipedia {n_(wiki)}" + (f", newspaper \\textit{{sme}} {s['sme']}" if s.get("sme") else "")
    if tb == "es_ancora":
        return ", ".join(f"{k} {n_(v)}" for k, v in sorted(s.items()))
    if tb == "cs_fictree":
        return f"fiction: {n_(c['documents'])} literary works, cut into chunks of at most 100 words by the maintainers"
    if tb in GENRE_NOTE:
        return GENRE_NOTE[tb]
    if all(k is None for k in s):
        return "not marked" + (f" ({n_(c['paragraph_marks'])} paragraph marks)" if c["paragraph_marks"] else "")
    return ", ".join(f"{SRC_NAMES.get((tb, k), k)} {n_(v)}" for k, v in sorted(s.items(), key=lambda kv: str(kv[0])))


# genres of the treebanks whose files mark no sources (from the metadata of their README files)
GENRE_NOTE = {"es_gsd": "not marked (metadata: blogs, news, reviews, Wikipedia)",
              "pt_gsd": "not marked (metadata: blogs and news; Brazilian Portuguese)"}
lines = ["\\begin{tabular}{@{}llrrp{6.6cm}@{}}", "\\toprule",
         "Treebank & Split & Sentences & Documents & Sources or genres (sentences) \\\\", "\\midrule"]
prev = None
pud = [comp[(tb, "test")] for tb in ("es_pud", "pt_pud", "cs_pud")]
assert len({(c["sentences"], c["documents"], tuple(sorted(c["sent_by_src"].items()))) for c in pud}) == 1
for (tb, split), c in comp.items():
    if tb in ("pt_pud", "cs_pud"):  # the three PUD treebanks hold the same sentences: one row
        continue
    if prev is not None and tb != prev:
        lines.append("\\addlinespace[2pt]")
    name = "PUD (es, pt, cs)" if tb == "es_pud" else NAMES[tb]
    what = describe(tb, split, c) + ("; the same sentences in the three languages" if tb == "es_pud" else "")
    lines.append(f"{name if tb != prev else ''} & {SPLIT[split]} & {n_(c['sentences'])} & "
                 f"{n_(c['documents']) if c['documents'] is not None else '--'} & \\raggedright {what} \\tabularnewline")
    prev = tb
lines += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(C_MS, "table_splits.tex"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
print({k: v for k, v in ex.items() if not k.startswith("Csp@") or "testdocs" in k})
