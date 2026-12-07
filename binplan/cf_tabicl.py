#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
cf_tabicl: TabICL as guesser. Regress d2h on the labels; per row, try
k-sized moves toward 8 goals (best centroid, 7 best labels); keep the
move TabICL scores best. Batched per fold (prep).
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
"""
from cf import *

def tabicl(data, lab):
  import numpy as np
  from tabicl import TabICLRegressor
  codes = {c.at: {v: j for j, v in enumerate(c.has)}
           for c in data.x if isa(c, Sym)}
  def enc(c, v):
    if v == "?": return c.mu if isa(c, Num) else -1
    return v if isa(c, Num) else codes[c.at].get(v, -1)
  X = lambda rows: np.array([[enc(c, r[c.at]) for c in data.x]
                             for r in rows], dtype=float)
  m = TabICLRegressor(device="cpu", n_jobs=1, random_state=1)
  m.fit(X(lab.rows), [lab.d2h(r) for r in lab.rows])
  goals = [mids(data, best(data, lab))] + sorted(lab.rows, key=lab.d2h)[:7]
  g = len(goals)
  def prep(rows, k, memo):
    cands = [toward(data, r, goal, k) for r in rows for goal in goals]
    ys = m.predict(X(cands))
    for i, r in enumerate(rows):
      j = min(range(g), key=lambda j: ys[i * g + j])
      memo[id(r)] = cands[i * g + j]
  return memoized(prep)
