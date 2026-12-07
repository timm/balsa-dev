#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
rivals: the cheap planners binplan is compared to (no extra libraries).
A planner maker takes (data, labels) and returns (row, k) -> new row
with at most k changes. The heavy ones (TabICL, DiCE, ...) are cf_*.py.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
"""
from math import exp
from random import choice, random, sample
from slope import *
from binplan import *
from xtree import xtree

def changed(a, b): return sum(x != y for x, y in zip(a, b))

def edit(row, pairs):                  # row, with (col, value) pairs set
  new = row[:]
  for c, v in pairs: new[c.at] = v
  return new

def randk(data, lab):                  # k random x columns, each set to
  def plan(row, k):                    # a random label's value
    cs = sample(data.x, min(k, len(data.x)))
    return edit(row, [(c, choice(lab.rows)[c.at]) for c in cs])
  return plan

def xk(data, lab):                     # top-k, with the k XTREE used
  xt, tk = xtree(data, lab), topk(data, lab)
  return lambda row, k: tk(row, changed(row, xt(row, k)))

def hybrid(data, lab):                 # XTREE's changes, then top-k
  xt, tk = xtree(data, lab), topk(data, lab)   # fills up to k
  def plan(row, k):
    new = xt(row, k)
    left = k - changed(row, new)
    return tk(new, left) if left > 0 else new
  return plan

# "rnd:" variants: the same method, on random labels from the same fold.
def rnd(data, lab):
  out = acquireRand(data, lab.train); out.train = lab.train
  return out

def rndnudge(data, lab): return topk(data, acquireRand(data, lab.train))

# binplan itself, as a planner -----------------------------------------
def binplanner(data, lab, n=None):
  bp = binplan(data, lab, n)
  return lambda row, k: plan(data, bp, row, k)

def rndbinplan(data, lab): return binplanner(data, rnd(data, lab))

# Static explanation: one ranked list of (attribute, value) for a whole
# data set. Rank x columns by how often Nudge changes them on the train
# rows (x only); values come from the best labels' centroid.
def explain(data, lab, train):
  goal = mids(data, best(data, lab))
  plan, n = topk(data, lab), {}
  for r in train:
    new = plan(r, k4or8(data))
    for c in data.x:
      if new[c.at] != r[c.at]: n[c.at] = n.get(c.at, 0) + 1
  cols = sorted(data.x, key=lambda c: -n.get(c.at, 0))
  return [(c, goal[c.at]) for c in cols if n.get(c.at)]

def static(data, lab):                 # one rule list for every row
  rules = explain(data, lab, lab.train)
  return lambda row, k: edit(row, rules[:k])

def rndstatic(data, lab): return static(data, rnd(data, lab))

# Ablation: how much contrast does binplan need? Same random labels,
# bins, list and k; only the bin scores change.
#   0: count the best rows in a bin                  (no contrast)
#   1: best rows, each weighed by mean(rest) - d2h   (contrast in y)
#   2: 1, minus rest rows weighed by d2h - mean(best) (binplan as it is)
def sidemap(data, lab, cuts, sides):   # col.at -> {bin: score}
  best, rest = bestRest(lab)
  mu = lambda rows: sum(map(lab.d2h, rows)) / len(rows)
  mb, mr = mu(best), mu(rest)
  ws = [(b, len(rest) * (mr - lab.d2h(b)) if sides else 1) for b in best]
  if sides == 2: ws += [(r, -len(best) * (lab.d2h(r) - mb)) for r in rest]
  tw = sum(w for _, w in ws if w > 0) or 1
  d = {c.at: {} for c in data.x}
  for row, w in ws:
    for c in data.x:
      v = binof(c, row[c.at], cuts)
      if v != "?": d[c.at][v] = d[c.at].get(v, 0) + w / tw
  return d

def sided(sides):                      # planner maker, one ablation arm
  def mk(data, lab):
    lab.rnd = lab.rnd or acquireRand(data, lab.train)   # arms share labels
    cuts = borders(data, lab.rnd.rows)
    ps = picks(data, sidemap(data, lab.rnd, cuts, sides))
    return lambda row, k: advise(data, row, ps, k, cuts)
  return mk

# Simulated annealing: scores mutants by the d2h of the nearest label
# (1nn). <= k changes, 1000 evaluations.
def sa(data, lab, steps=1000, t0=.1):
  guess = nn(data, lab)
  def plan(row, k):
    now = most = row; e = emost = guess(row)
    for i in range(steps):
      c, new = choice(data.x), now[:]
      new[c.at] = row[c.at] if random() < .2 else choice(lab.rows)[c.at]
      if changed(row, new) > k: continue
      en, t = guess(new), t0 * (1 - i / steps) + 1E-32
      if en <= e or random() < exp((e - en) / t): now, e = new, en
      if (e, changed(row, now)) < (emost, changed(row, most)):
        most, emost = now, e
    return most
  return plan

allx = lambda d: len(d.x)              # k for XTREE: as many as it likes

PLANNERS = {"nudge": (topk, k4or8), "nbn": (nbn, k4or8),
            "xtree": (xtree, allx), "alves": (alves, k4or8),
            "random": (randk, k4or8), "hybrid": (hybrid, k4or8),
            "sa": (sa, k4or8)}
