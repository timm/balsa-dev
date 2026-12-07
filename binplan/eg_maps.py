#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
eg_maps: binplan's map (and two older maps) on 4 sets, as JSON: how
stable is the advice from fold to fold?
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
"""
import json
from random import choice
from rig import *
from binplan import *

FOUR = ["config/SS-A", "misc/auto93", "process/nasa93dem",
        "misc/Wine_quality"]

def add(d, at, v, w): d[at][v] = d[at].get(v, 0) + w

# Bootstrap map: resample the labels (no new labels). Per resample, the
# bin holding best's centroid gets +1, rest's gets -1 (same bin: 0).
# d = that sum / resamples, -1..1. Advice = bin of max d; sep = sum|d|/2,
# 0 = best and rest centroids always share a bin, 1 = never.
def bootmap(data, lab, cuts, n=100):   # col.at -> {bin: d}
  d = {c.at: {} for c in data.x}
  m = len(lab.rows); k = max(2, int(m ** the.bexp))
  for _ in range(n):
    rows = sorted((choice(lab.rows) for _ in range(m)), key=lab.d2h)
    for w, mid in ((1, mids(data, rows[:k])), (-1, mids(data, rows[k:]))):
      for c in data.x: add(d, c.at, binof(c, mid[c.at], cuts), w / n)
  return d

def onemap(data, lab, cuts, n=None):   # col.at -> {bin: w}: 1 sort, 2 mids
  rows = sorted(lab.rows, key=lab.d2h)
  k = max(2, int(len(rows) ** the.bexp))
  b, r = rows[:k], rows[k:]
  wb = 1 - sum(map(lab.d2h, b)) / len(b)  # +(1 - d2h) of best
  wr = sum(map(lab.d2h, r)) / len(r) - 1  # (d2h - 1) of rest
  d = {c.at: {} for c in data.x}
  for w, mid in ((wb, mids(data, b)), (wr, mids(data, r))):
    for c in data.x: add(d, c.at, binof(c, mid[c.at], cuts), w)
  return d

def sep(d): return sum(map(abs, d.values())) / 2

def lows(cuts, at): return cuts[at][1] if at in cuts else None

# binplan's map: fold 0's map, and how often (of 10 folds) each bin was
# picked. Cuts come from each fold's labels; num bins matched by rank.
def eg_mapp():
  for name in FOUR:
    data = load(name); seen, maps = {}, []
    key = lambda cuts, at, v: cuts[at][1].index(v) if at in cuts else v
    for f, train, test in folds(data):
      lab = acquireRand(data, train); cuts = borders(data, lab.rows)
      d = pairmap(data, lab, cuts); maps.append((cuts, d))
      for at, v, x in picks(data, d):
        kv = (at, key(cuts, at, v)); seen[kv] = seen.get(kv, 0) + 1
    cuts, d = maps[0]; chosen, cols = picks(data, d), []
    for c in data.x:
      mine = [(v, x) for at, v, x in chosen if at == c.at]
      if mine:
        cols.append(dict(name=c.txt, bins=lows(cuts, c.at),
          d={str(v): x for v, x in d[c.at].items()},
          picks=[str(v) for v, x in mine], top=max(x for v, x in mine),
          folds={str(v): seen.get((c.at, key(cuts, c.at, v)), 0)
                 for v in d[c.at]}))
    cols.sort(key=lambda x: -x["top"])
    print(json.dumps(dict(set=name, k=k4or8(data), nfolds=len(maps),
                          cols=cols)), flush=True)

def eg_mapc(): eg_mapb(how=onemap)     # 1-sort map

def eg_mapb(n=100, how=bootmap):       # bootstrap map
  for name in FOUR:
    data = load(name)
    k, D, tops, advs, cuts = k4or8(data), {}, [], [], borders(data)
    fs = list(xval(data.rows))         # (all folds drawn up front)
    for f, (train, test) in enumerate(fs):
      seed(the.seed + f)
      d = how(data, acquireRand(data, train), cuts, n)
      tops.append(sorted(data.x, key=lambda c: -sep(d[c.at]))[:k])
      advs.append({c.at: max(d[c.at], key=d[c.at].get) for c in data.x})
      for c in data.x:
        D[c.at] = D.get(c.at) or {}
        for v, x in d[c.at].items(): add(D, c.at, v, x / len(fs))
    cols = []
    for c in data.x:
      d = D[c.at]; adv = max(d, key=d.get)
      cols.append(dict(name=c.txt, bins=lows(cuts, c.at), sep=sep(d),
        adv=str(adv), d={str(v): x for v, x in d.items()},
        top=sum(c in t for t in tops),
        agree=sum(a[c.at] == adv for a in advs)))
    cols.sort(key=lambda x: -x["sep"])
    print(json.dumps(dict(set=name, k=k, folds=len(fs), cols=cols[:k])),
          flush=True)
