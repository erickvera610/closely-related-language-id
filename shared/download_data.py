"""Download the pinned public data of the study and check the SHA-256 digests.

Usage:  python download_data.py <work_dir> <part> [<part> ...]
Files are written to <work_dir>/.cache/data (datasets) and <work_dir>/.cache/hf (models),
the layout that the experiment scripts expect (they read the environment variable
CS_WORKDIR, which must point to <work_dir>). Digests and versions are those of the
files used for the reported results and are listed in the manifest files next to
this script.

Parts
  ud        Universal Dependencies r2.19 study treebanks, from the UniversalDependencies repositories on GitHub at tag r2.19 (ud_manifest.json)
  ud_extra  test files of other UD r2.19 treebanks (ud_extra_manifest.json)
  openlid   the language identifier OpenLID-v3 at a pinned revision
"""
import hashlib
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
work = sys.argv[1]
parts = set(sys.argv[2:])
if not parts:
    raise SystemExit(__doc__)
DATA = os.path.join(work, ".cache", "data")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, out, digest):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if not os.path.exists(out) or sha256(out) != digest:
        print("downloading", url, flush=True)
        urllib.request.urlretrieve(url, out)
    got = sha256(out)
    if got != digest:
        raise SystemExit(f"checksum mismatch for {out}: {got} != {digest}")


if "ud" in parts:
    lang = {"UD_Spanish-AnCora": "es", "UD_Portuguese-Bosque": "pt", "UD_Czech-CAC": "cs",
            "UD_Slovak-SNK": "sk", "UD_Danish-DDT": "da", "UD_Norwegian-Bokmaal": "nb"}
    man = json.load(open(os.path.join(HERE, "ud_manifest.json")))
    for key, v in man.items():
        repo, fname = key.split("/", 1)
        url = f"https://raw.githubusercontent.com/UniversalDependencies/{repo}/{v['tag']}/{fname}"
        fetch(url, os.path.join(DATA, "ud", lang[repo], fname), v["sha256"])
    json.dump(man, open(os.path.join(DATA, "ud", "ud_manifest.json"), "w"), indent=1)

if "ud_extra" in parts:
    folder = {"UD_Spanish-PUD": "es_pud", "UD_Portuguese-PUD": "pt_pud", "UD_Czech-PUD": "cs_pud",
              "UD_Spanish-GSD": "es_gsd", "UD_Portuguese-GSD": "pt_gsd", "UD_Czech-FicTree": "cs_fictree"}
    man = json.load(open(os.path.join(HERE, "ud_extra_manifest.json")))
    for key, v in man.items():
        repo, fname = key.split("/", 1)
        url = f"https://raw.githubusercontent.com/UniversalDependencies/{repo}/{v['tag']}/{fname}"
        fetch(url, os.path.join(DATA, "ud_extra", folder[repo], fname), v["sha256"])
    json.dump(man, open(os.path.join(DATA, "ud_extra", "ud_extra_manifest.json"), "w"), indent=1)

if "openlid" in parts:
    from huggingface_hub import hf_hub_download
    hf_hub_download("HPLT/OpenLID-v3", "openlid-v3.bin", revision="6b9560483e17e42f48d86cebf22b4b58dffeaa70",
                    cache_dir=os.path.join(work, ".cache", "hf"))

print("done")
