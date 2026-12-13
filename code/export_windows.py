"""Export the window sets of Paper C as JSON-lines files, with checksums.

Usage:  CS_WORKDIR=<work_dir> python code/export_windows.py <out_dir> [--with-gsd] [--with-fictree]

Writes into <out_dir>:
  <condition>_seed<k>.jsonl        training, validation and test windows of the
                                   conditions len20, len50, len100, nodiac50,
                                   shuffle50, translit50 and mix50 (seeds 0-2)
  xsource_pud_seed<k>.jsonl        test windows from the PUD treebanks
  control_<set>_seed<k>.jsonl      Czech and Slovak windows of the control (held:
                                   held-out training documents; work-<name>: one
                                   Slovak source held out), training and test
  SHA256SUMS                       SHA-256 sum of every file above
Every line is a JSON object with the split, the language, the block index of the
window inside its split (the unit of the cluster bootstrap), the document of the
block where the treebank marks documents ("doc"), and the window text.
Two sets of evaluation windows are not part of the released window sets and are
written only on request, from the user's own copy of the UD release:
  --with-gsd      xsource_gsd_seed<k>.jsonl: Spanish and Portuguese GSD. The READMEs
                  of these treebanks place the annotations under CC BY-SA 4.0 and say
                  of the underlying sentences that the provider claims no ownership
                  or copyright and that they may be protected in some jurisdictions.
  --with-fictree  xsource_fictree_seed<k>.jsonl: Czech FicTree (CC BY-NC-SA 4.0).
"""
import hashlib
import json
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_C_DIR"], "code")
sys.path.insert(0, CODE)
import lid_data as LD  # noqa: E402
import lid_experiments as LE  # noqa: E402

out = os.path.abspath(sys.argv[1])
with_fictree = "--with-fictree" in sys.argv[2:]
with_gsd = "--with-gsd" in sys.argv[2:]
W = os.environ["CS_WORKDIR"]
UD = os.path.join(W, ".cache", "data", "ud")
UDX = os.path.join(W, ".cache", "data", "ud_extra")
os.makedirs(out, exist_ok=True)
blocks = LD.load_blocks(UD)
tblocks = LD.transform_blocks(blocks, "translit")
docs = {}
for lang in LD.LANGS:
    for split, uds in LD.SPLITS.items():
        meta = LD.read_sentences_meta(os.path.join(UD, lang, f"{LD.TREEBANKS[lang]}-ud-{uds}.conllu"))
        docs[(lang, split)] = LD.make_blocks_meta(meta)[1]
XSRC = {"pud": {"es": "es_pud", "pt": "pt_pud", "cs": "cs_pud"}}
if with_gsd:
    XSRC["gsd"] = {"es": "es_gsd", "pt": "pt_gsd"}
if with_fictree:
    XSRC["fictree"] = {"cs": "cs_fictree"}
cp = LD.control_parts(UD)
N_TR, N_TE = LD.N_PER_LANG["train"], LD.N_PER_LANG["test"]


def line(split, lang, block, text, doc=None):
    d = {"split": split, "lang": lang, "block": int(block)}
    if doc is not None:
        d["doc"] = doc
    d["text"] = text
    return json.dumps(d, ensure_ascii=False) + "\n"


written = []
for seed in (0, 1, 2):
    sets_all = {c: LE.get_sets(blocks, L, k, seed) for c, L, k in LE.CONDITIONS}
    sets_all["translit50"] = LD.build_windows(tblocks, 50, LD.N_PER_LANG, seed=seed)
    sets_all["mix50"] = LD.mix_nodiac(sets_all["len50"], seed)
    for cond, sets in sets_all.items():
        name = f"{cond}_seed{seed}.jsonl"
        with open(os.path.join(out, name), "w", encoding="utf-8") as fh:
            for split, ws in sets.items():
                for t, l, b in zip(ws.texts, ws.labels, ws.blocks):
                    fh.write(line(split, l, b, t, docs[(l, split)][b]))
        written.append(name)
    for src, langs in XSRC.items():
        meta = {lg: LD.read_sentences_meta(os.path.join(UDX, tb, f"{tb}-ud-test.conllu")) for lg, tb in langs.items()}
        bl = {lg: LD.make_blocks_meta(m)[0] for lg, m in meta.items()}
        dc = {lg: LD.make_blocks_meta(m)[1] for lg, m in meta.items()}
        ws = LD.sample_windows(bl, 50, 400, seed)
        name = f"xsource_{src}_seed{seed}.jsonl"
        with open(os.path.join(out, name), "w", encoding="utf-8") as fh:
            for t, l, b in zip(ws.texts, ws.labels, ws.blocks):
                fh.write(line("test", l, b, t, dc[l][b]))
        written.append(name)
    # Czech/Slovak control: the windows that replace the reference windows of the two languages
    name = f"control_held_seed{seed}.jsonl"
    with open(os.path.join(out, name), "w", encoding="utf-8") as fh:
        for j, lang in enumerate(("cs", "sk")):
            d = cp["held"][lang]
            tx, bl_ = LD.control_windows(d["kept"], N_TR, seed, 11 + j)
            for t, b in zip(tx, bl_):
                fh.write(line("train", lang, b, t))
            tx, bl_ = LD.control_windows(d["held"], N_TE, seed, 21 + j)
            for t, b in zip(tx, bl_):
                fh.write(line("test", lang, b, t, d["held_docs"][b]))
    written.append(name)
    for j, w in enumerate(LD.SNK_WORKS):
        d = cp["works"][w]
        name = f"control_work-{w}_seed{seed}.jsonl"
        with open(os.path.join(out, name), "w", encoding="utf-8") as fh:
            tx, bl_ = LD.control_windows(d["rest"], N_TR, seed, 31 + j)
            for t, b in zip(tx, bl_):
                fh.write(line("train", "sk", b, t))
            tx, bl_ = LD.control_windows(d["work"], N_TE, seed, 41 + j)
            for t, b in zip(tx, bl_):
                fh.write(line("test", "sk", b, t, d["work_docs"][b]))
        written.append(name)
with open(os.path.join(out, "SHA256SUMS"), "w") as fh:
    for name in sorted(written):
        h = hashlib.sha256(open(os.path.join(out, name), "rb").read()).hexdigest()
        fh.write(f"{h}  {name}\n")
print(len(written), "window files and SHA256SUMS written to", out)
