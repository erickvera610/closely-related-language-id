"""Cross-check the numbers in a manuscript against its result files.

Usage: python3 check_numbers.py <paper_dir> <prefix>   (prefix: the letter of the result macros of the paper)

1. Every result macro used in the .tex files must be defined in
   results_macros.tex (the macros themselves are generated from the CSVs).
2. Every number written directly in the prose of the .tex files (outside
   macros, labels, references and citations) is listed with its context, so
   that each one can be checked by hand against the design or the results.
3. Independent recomputation: a sample of macros is recomputed from the raw
   per-run CSV files and saved predictions with code that does not share the
   report scripts. This part is specific to a paper and lives in
   check_numbers_<prefix>.py next to this file.
Exit status 1 if check 1 or 3 fails.
"""
import json
import os
import re
import sys

import pandas as pd

paper, prefix = sys.argv[1], sys.argv[2]
ms = os.path.join(paper, "manuscript")
res = os.path.join(paper, "results")
macros = {}
for line in open(os.path.join(ms, "results_macros.tex"), encoding="utf-8"):
    m = re.match(r"\\expandafter\\def\\csname (.+?)\\endcsname\{(.*)\}$", line.strip())
    if m:
        macros[m.group(1)] = m.group(2)

# named wrapper macros: \Cacc{a}{b} -> Cacc@a@b etc.
wrappers = {}
for line in open(os.path.join(ms, "results_macros.tex"), encoding="utf-8"):
    m = re.match(r"\\newcommand\{\\(\w+)\}\[(\d)\]\{(.*)\}$", line.strip())
    if m and "get{" in m.group(3):
        # every result macro that the wrapper prints (a wrapper may print several, e.g. an interval)
        wrappers[m.group(1)] = (int(m.group(2)), re.findall(r"\\\w+get\{([^}]+)\}", m.group(3)))
tex_files = [f for f in os.listdir(ms) if f.endswith(".tex") and not f.startswith("table_")
             and f not in ("results_macros.tex",)]
used, missing = set(), set()
direct = []
for f in sorted(tex_files):
    txt = open(os.path.join(ms, f), encoding="utf-8").read()
    for name in re.findall(r"\\" + prefix + r"x\{([^}]*)\}", txt):
        used.add(name)
    for w, (n, pats) in wrappers.items():
        for args in re.findall(r"\\" + w + r"(?![A-Za-z])(" + r"\{[^}]*\}" * n + r")", txt):
            parts = re.findall(r"\{([^}]*)\}", args)
            for pat in pats:
                name = pat
                for i, a in enumerate(parts, 1):
                    name = name.replace(f"#{i}", a)
                used.add(name)
    # numbers written directly in prose
    clean = re.sub(r"%.*", "", txt)
    clean = re.sub(r"\\(cite[pt]?|ref|label|input|includegraphics|url|eqref)(\[[^\]]*\])?\{[^}]*\}", " ", clean)
    clean = re.sub(r"\\" + prefix + r"\w*(\{[^}]*\})+", " MACRO ", clean)
    for w in wrappers:
        clean = re.sub(r"\\" + w + r"(?![A-Za-z])(\{[^}]*\})+", " MACRO ", clean)
    for m in re.finditer(r"(?<![\w@])\d[\d{,}.]*", clean):
        s = clean[max(0, m.start() - 60): m.end() + 40].replace("\n", " ")
        direct.append((f, m.group(0), s))
for name in sorted(used):
    if name not in macros:
        missing.add(name)
print(f"[1] macros used: {len(used)}; defined: {len(macros)}; missing: {len(missing)}")
for name in sorted(missing):
    print("    MISSING", name)
print(f"[2] numbers written directly in the prose: {len(direct)}")
for f, num, ctx in direct:
    print(f"    {f}: {num!r:>10}  ...{ctx}...")

# ---------------------------------------------------------------- 3. independent recomputation
fails = 0
n_checked = 0


def check(name, value, tol=0.051):
    """Compare a macro with a recomputed value (macros that are not defined are skipped)."""
    global fails, n_checked
    if name not in macros:
        return
    try:
        got = float(macros[name].replace("{,}", "").replace(",", "").replace("$-$", "-"))
    except ValueError:
        return
    n_checked += 1
    if abs(got - value) > tol:
        fails += 1
        print(f"    MISMATCH {name}: macro {got} vs recomputed {value:.3f}")


def fail(message):
    global fails
    fails += 1
    print(message)


plugin = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"check_numbers_{prefix}.py")
if os.path.exists(plugin):
    exec(compile(open(plugin, encoding="utf-8").read(), plugin, "exec"))
else:
    print(f"    no recomputation module for prefix {prefix} ({os.path.basename(plugin)} not found)")
print(f"[3] independent recomputation: {n_checked} macros compared, {fails} mismatches")
sys.exit(1 if (missing or fails) else 0)
