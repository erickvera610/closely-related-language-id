"""Data pipeline for the closely-related-language identification study (Paper C).

Builds fixed-length character windows from Universal Dependencies (UD) r2.19
treebanks for six Latin-script languages forming three closely related pairs:
Spanish/Portuguese, Czech/Slovak and Danish/Norwegian Bokmaal.

Protocol
--------
* The official UD train/dev/test files are used as train/validation/test.
  Splitting therefore happens before any window is cut.
* Inside each split, consecutive sentences are grouped into blocks of
  BLOCK_SENTS sentences (UD files carry no paragraph markup for most of these
  treebanks). Windows are cut from blocks, never across blocks.
* Preprocessing: Unicode NFC, lowercase, keep Latin letters (with diacritics)
  and spaces, every other character becomes a space, whitespace collapsed.
* From each block at most CAP_PER_BLOCK non-overlapping windows of length L
  are taken; then the same number of windows is sampled for every language.
"""
from __future__ import annotations

import os
import random
import re
import unicodedata
from dataclasses import dataclass

LANGS = ["es", "pt", "cs", "sk", "da", "nb"]
PAIRS = [("es", "pt"), ("cs", "sk"), ("da", "nb")]
LANG_NAMES = {"es": "Spanish", "pt": "Portuguese", "cs": "Czech",
              "sk": "Slovak", "da": "Danish", "nb": "Norwegian Bokmaal"}
TREEBANKS = {"es": "es_ancora", "pt": "pt_bosque", "cs": "cs_cac",
             "sk": "sk_snk", "da": "da_ddt", "nb": "no_bokmaal"}
SPLITS = {"train": "train", "val": "dev", "test": "test"}
BLOCK_SENTS = 4
CAP_PER_BLOCK = 4
N_PER_LANG = {"train": 2000, "val": 400, "test": 400}

# Letters that are not decomposed by NFD but carry a diacritic-like stroke.
_STROKE_MAP = {"ø": "o", "ł": "l", "đ": "d", "ŧ": "t", "ħ": "h"}


def _is_latin_letter(ch: str) -> bool:
    if not ch.isalpha():
        return False
    try:
        return "LATIN" in unicodedata.name(ch)
    except ValueError:
        return False


def clean_text(text: str) -> str:
    """NFC, lowercase, keep Latin letters and spaces, collapse whitespace."""
    text = unicodedata.normalize("NFC", text).lower()
    out = [ch if _is_latin_letter(ch) else " " for ch in text]
    return re.sub(r"\s+", " ", "".join(out)).strip()


def strip_diacritics(text: str) -> str:
    """Remove combining marks (NFD) and map stroke letters (e.g. o-slash -> o).

    Ligature letters such as ae (U+00E6) are letters, not diacritics, and are kept.
    """
    decomposed = unicodedata.normalize("NFD", text)
    base = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    base = "".join(_STROKE_MAP.get(ch, ch) for ch in base)
    return unicodedata.normalize("NFC", base)


def shuffle_chars(window: str, rng: random.Random) -> str:
    chars = list(window)
    rng.shuffle(chars)
    return "".join(chars)


def read_sentences(path: str) -> list[str]:
    sents = []
    with open(path, encoding="utf8") as fh:
        for line in fh:
            if line.startswith("# text ="):
                sents.append(line[len("# text ="):].strip())
    return sents


def make_blocks(sents: list[str], block_sents: int = BLOCK_SENTS) -> list[str]:
    blocks = []
    for i in range(0, len(sents), block_sents):
        txt = clean_text(" ".join(sents[i:i + block_sents]))
        if txt:
            blocks.append(txt)
    return blocks


def candidate_windows(blocks: list[str], length: int, cap: int,
                      rng: random.Random) -> list[tuple[int, str]]:
    """Non-overlapping windows; at most `cap` per block, chosen at random.

    Returns (block_index, window) pairs.
    """
    out = []
    for b_idx, blk in enumerate(blocks):
        n = len(blk) // length
        if n == 0:
            continue
        # random phase so that windows do not always start at block start
        slack = len(blk) - n * length
        offset = rng.randint(0, slack) if slack > 0 else 0
        starts = [offset + k * length for k in range(n)]
        rng.shuffle(starts)
        for s in starts[:cap]:
            out.append((b_idx, blk[s:s + length]))
    return out


@dataclass
class WindowSet:
    texts: list[str]
    labels: list[str]
    blocks: list[int]


def load_blocks(ud_dir: str) -> dict:
    """blocks[lang][split] -> list of cleaned block strings."""
    blocks = {}
    for lang in LANGS:
        blocks[lang] = {}
        for split, ud_split in SPLITS.items():
            path = os.path.join(ud_dir, lang, f"{TREEBANKS[lang]}-ud-{ud_split}.conllu")
            blocks[lang][split] = make_blocks(read_sentences(path))
    return blocks


def availability(blocks: dict, length: int, cap: int = CAP_PER_BLOCK, seed: int = 0) -> dict:
    rng = random.Random(seed)
    return {(lang, split): len(candidate_windows(blocks[lang][split], length, cap, rng))
            for lang in LANGS for split in SPLITS}


def build_windows(blocks: dict, length: int, n_per_lang: dict, seed: int,
                  cap: int = CAP_PER_BLOCK) -> dict[str, WindowSet]:
    """Sample the same number of windows per language for each split."""
    rng = random.Random(1000 * seed + length)
    sets = {}
    for split in SPLITS:
        texts, labels, blks = [], [], []
        for lang in LANGS:
            cands = candidate_windows(blocks[lang][split], length, cap, rng)
            k = n_per_lang[split]
            if len(cands) < k:
                raise ValueError(f"{lang}/{split}: {len(cands)} windows < {k}")
            chosen = rng.sample(cands, k)
            for b_idx, w in chosen:
                texts.append(w)
                labels.append(lang)
                blks.append(b_idx)
        sets[split] = WindowSet(texts, labels, blks)
    return sets


def transform(sets: dict[str, WindowSet], kind: str, seed: int) -> dict[str, WindowSet]:
    """Apply the same change to train, validation and test windows."""
    if kind == "clean":
        return sets
    rng = random.Random(7919 * seed + 17)
    out = {}
    for split, ws in sets.items():
        if kind == "nodiac":
            texts = [strip_diacritics(t) for t in ws.texts]
        elif kind == "shuffle":
            texts = [shuffle_chars(t, rng) for t in ws.texts]
        else:
            raise ValueError(kind)
        out[split] = WindowSet(texts, list(ws.labels), list(ws.blocks))
    return out


# ----------------------------------------------------------------------------
# Revision (round 1): transliteration variant, mixtures, other treebanks
# ----------------------------------------------------------------------------
_TRANSLIT_DANO = {"æ": "ae", "ø": "oe", "å": "aa"}


def translit_text(text: str, lang: str) -> str:
    """Diacritic-free text with the conventional fallback spellings.

    Danish and Norwegian Bokmaal write ae, oe and aa for the letters ae-ligature,
    o-slash and a-ring when these are unavailable; the other languages simply drop
    the marks (strip_diacritics). Applied to whole blocks before windowing, because
    the Danish/Norwegian fallbacks change the length of the text.
    """
    if lang in ("da", "nb"):
        text = "".join(_TRANSLIT_DANO.get(ch, ch) for ch in text)
    return strip_diacritics(text)


def transform_blocks(blocks: dict, kind: str) -> dict:
    """Block-level transformation (currently only 'translit')."""
    if kind != "translit":
        raise ValueError(kind)
    return {lang: {split: [translit_text(b, lang) for b in bl] for split, bl in sp.items()}
            for lang, sp in blocks.items()}


def mix_nodiac(sets: dict, seed: int, share: float = 0.5, splits=("train", "val")) -> dict:
    """Strip diacritics from a random `share` of the windows of each language in `splits`."""
    rng = random.Random(104729 * seed + 3)
    out = {}
    for split, ws in sets.items():
        if split not in splits:
            out[split] = ws
            continue
        texts = list(ws.texts)
        for lang in LANGS:
            idx = [i for i, l in enumerate(ws.labels) if l == lang]
            for i in rng.sample(idx, int(round(share * len(idx)))):
                texts[i] = strip_diacritics(texts[i])
        out[split] = WindowSet(texts, list(ws.labels), list(ws.blocks))
    return out


def load_blocks_from(paths: dict) -> dict:
    """blocks[lang] -> list of cleaned blocks for arbitrary CoNLL-U files {lang: path}."""
    return {lang: make_blocks(read_sentences(p)) for lang, p in paths.items()}


def sample_windows(blocks_by_lang: dict, length: int, n_per_lang: int, seed: int,
                   cap: int = CAP_PER_BLOCK) -> WindowSet:
    """Test windows from other sources: the same procedure as build_windows for one split."""
    rng = random.Random(1000 * seed + length + 555)
    texts, labels, blks = [], [], []
    for lang, bl in blocks_by_lang.items():
        cands = candidate_windows(bl, length, cap, rng)
        chosen = rng.sample(cands, min(n_per_lang, len(cands)))
        for b_idx, w in chosen:
            texts.append(w)
            labels.append(lang)
            blks.append(b_idx)
    return WindowSet(texts, labels, blks)


# ----------------------------------------------------------------------------
# Revision (round 2): documents and sources of the sentences, and the Czech/Slovak control
# ----------------------------------------------------------------------------
def read_sentences_meta(path: str) -> list[dict]:
    """Sentences of a CoNLL-U file with their identifiers.

    Returns one dict per sentence: text, sent_id, doc (identifier of the document, or None when
    the file marks none) and source (sub-corpus or genre, where the identifiers encode one).
      * `# newdoc id = X` / `# newdoc_id = X` lines give the document (AnCora, Bosque, CAC, PUD, FicTree).
      * UD_Slovak-SNK has no such lines; its sentence identifiers have the form source:text:sentence,
        and the first two fields identify the text.
      * DDT, the Bokmaal treebank and GSD mark no documents (doc is None).
    Source: SNK, the first field of the sentence identifier; CAC, the first letter of the document
    identifier (a: administrative, n: newspapers, s: scientific); Bosque, CF (CETENFolha, Brazilian)
    or CP (CETEMPublico, European); AnCora, the sub-corpus prefix; PUD, n (news) or w (Wikipedia).
    """
    tb = os.path.basename(path).split("-ud-")[0]
    out, doc, sid = [], None, None
    with open(path, encoding="utf8") as fh:
        for line in fh:
            if line.startswith("# newdoc"):
                doc = line.split("=", 1)[1].strip() if "=" in line else f"doc{len(out)}"
            elif line.startswith("# sent_id"):
                sid = line.split("=", 1)[1].strip()
            elif line.startswith("# text ="):
                d, src = doc, None
                if tb == "sk_snk":
                    parts = sid.split(":")
                    d, src = ":".join(parts[:2]), parts[0]
                elif tb in ("cs_cac", "cs_pud", "es_pud", "pt_pud") and d:
                    src = d[0]
                elif tb == "pt_bosque" and d:
                    src = d[:2]
                elif tb == "es_ancora" and sid:
                    m = re.match(r"(3LB-CAST|CESS-CAST-[A-Z])", sid)
                    src = m.group(1) if m else None
                out.append({"text": line[len("# text ="):].strip(), "sent_id": sid, "doc": d, "source": src})
    return out


def make_blocks_meta(meta: list[dict], block_sents: int = BLOCK_SENTS):
    """Blocks as in make_blocks, with the document and source of the first sentence of each block.

    Returns (blocks, docs, sources); the three lists are aligned with the block indices that
    candidate_windows and WindowSet.blocks use (empty blocks are skipped, as in make_blocks).
    """
    blocks, docs, sources = [], [], []
    for i in range(0, len(meta), block_sents):
        chunk = meta[i:i + block_sents]
        txt = clean_text(" ".join(m["text"] for m in chunk))
        if txt:
            blocks.append(txt)
            docs.append(chunk[0]["doc"])
            sources.append(chunk[0]["source"])
    return blocks, docs, sources


CONTROL_HOLD = 0.15  # share of the training documents held out in the Czech/Slovak control
SNK_WORKS = ["rozpravky", "psiakoza", "orwell1984", "mojaprvalaska"]  # the four largest sources of the SNK training file


def control_parts(ud_dir: str, seed: int = 0) -> dict:
    """Material of the Czech/Slovak control (second revision), built from the training files only.

    held:  for Czech (CAC) and Slovak (SNK), CONTROL_HOLD of the training documents are drawn at
           random within each source (CAC: the three genres; SNK: the fourteen source texts) and
           held out; `kept` are the blocks of the remaining training sentences, `held` the blocks
           of the held-out documents (with the document of each block).
    works: for each of the four largest SNK sources, the blocks of that source (`work`) and the
           blocks of all other SNK training sentences (`rest`).
    The split of the documents does not depend on the window seed (`seed` here is a constant).
    """
    out = {"held": {}, "works": {}}
    for lang in ("cs", "sk"):
        meta = read_sentences_meta(os.path.join(ud_dir, lang, f"{TREEBANKS[lang]}-ud-train.conllu"))
        by_src = {}
        for m in meta:
            by_src.setdefault(m["source"], [])
            if m["doc"] not in by_src[m["source"]]:
                by_src[m["source"]].append(m["doc"])
        rng = random.Random(977 + seed + (0 if lang == "cs" else 1))
        held_docs = set()
        for src in sorted(by_src):
            docs = by_src[src]
            k = int(round(CONTROL_HOLD * len(docs)))
            held_docs.update(rng.sample(docs, k))
        kept = [m for m in meta if m["doc"] not in held_docs]
        held = [m for m in meta if m["doc"] in held_docs]
        kb, _, _ = make_blocks_meta(kept)
        hb, hd, hs = make_blocks_meta(held)
        out["held"][lang] = {"kept": kb, "held": hb, "held_docs": hd, "held_sources": hs,
                             "n_docs": len({m["doc"] for m in meta}), "n_held_docs": len(held_docs),
                             "n_sents": len(meta), "n_held_sents": len(held)}
        if lang == "sk":
            for w in SNK_WORKS:
                wb, wd, _ = make_blocks_meta([m for m in meta if m["source"] == w])
                rb, _, _ = make_blocks_meta([m for m in meta if m["source"] != w])
                out["works"][w] = {"work": wb, "work_docs": wd, "rest": rb,
                                   "n_sents": sum(1 for m in meta if m["source"] == w)}
    return out


def control_windows(blocks: list[str], n: int, seed: int, salt: int, length: int = 50,
                    cap: int = CAP_PER_BLOCK) -> tuple[list[str], list[int]]:
    """`n` windows from `blocks`, sampled like build_windows; returns (texts, block indices)."""
    rng = random.Random(1000003 * seed + 7919 * salt + length)
    cands = candidate_windows(blocks, length, cap, rng)
    if len(cands) < n:
        raise ValueError(f"{len(cands)} candidate windows < {n}")
    chosen = rng.sample(cands, n)
    return [w for _, w in chosen], [b for b, _ in chosen]
