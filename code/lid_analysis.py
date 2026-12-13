"""Analyses for Paper C beyond the main runs.

* pair_divergence: Jensen-Shannon divergence between the two languages of each
  pair, for character unigram, bigram and trigram distributions, with and without
  diacritics (training windows of the reference setting).
The contrasts and their cluster-bootstrap intervals are computed in
lid_revision_analysis.py.
"""
from __future__ import annotations

import collections

import numpy as np

import lid_data as LD


def _dist(texts, order):
    c = collections.Counter()
    for t in texts:
        if order == 1:
            c.update(t)
        else:
            c.update(t[i:i + order] for i in range(len(t) - order + 1))
    return c


def jsd(c1, c2):
    keys = sorted(set(c1) | set(c2))
    p = np.array([c1.get(k, 0) for k in keys], float)
    q = np.array([c2.get(k, 0) for k in keys], float)
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    def kl(a, b):
        nz = a > 0
        return np.sum(a[nz] * np.log2(a[nz] / b[nz]))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def pair_divergence(sets_by_kind):
    """sets_by_kind: {'clean': WindowSet(train), 'nodiac': WindowSet(train)}."""
    rows = []
    for kind, ws in sets_by_kind.items():
        by_lang = collections.defaultdict(list)
        for t, l in zip(ws.texts, ws.labels):
            by_lang[l].append(t)
        for a, b in LD.PAIRS:
            for order in (1, 2, 3):
                rows.append({"kind": kind, "pair": f"{a}-{b}", "order": order,
                             "jsd_bits": jsd(_dist(by_lang[a], order), _dist(by_lang[b], order))})
    return rows
