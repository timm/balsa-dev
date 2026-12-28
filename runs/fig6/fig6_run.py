#!/usr/bin/env python3
# fig6 driver: one per-set line. Column 1: enuf-as-mutator (45 random
# labels, no acquire; apply the top-4 bins). Rest: the cheap fig5
# planners under their original best/rest acquire. The eval is the
# old rig's shootout(), untouched: 5x2 folds, 100 test rows, win
# gain via the 128-neighbour referee. usage: fig6_run.py file.csv
import os, sys
sys.path.insert(0, os.path.expanduser("~/gh/balsa-dev/notbad"))
from notbad_eg import *      # shootout, planners, Tbl, csv, the, ...
import notbad_eg as N          # _dice, _revise hide from import-*

BIG = 1e32

def within(x, lo, hi):
  if x == "?": return False
  return x == lo if lo == hi else lo <= x < hi

def discretize(lst, bins=5):           # == enuf-dev lib.discretize
  lst = sorted(v for v in lst if v != "?")
  cuts = sorted(set(lst[::max(1, len(lst) // bins)][:bins]))[1:]
  return list(zip([-BIG] + cuts, cuts + [BIG]))

def xbins(data, bins=5):               # == enuf-dev data.xbins
  for c in data.x:
    vals = [r[c.at] for r in data.rows]
    if isa(c, Sym):
      for x in sorted(set(v for v in vals if v != "?")):
        yield c.at, x, x
    else:
      for lo, hi in discretize(vals, bins):
        yield c.at, lo, hi

# enuf's model (plan.py bestBins), then the old advise() move: a row
# outside a top bin gets that bin's representative value. A numeric
# bin writes the median label value inside it (its edges can be
# +-BIG, which are not writable values).
BINS = {}        # arm -> bins each plan really held, after dedup

def enuf(data, lab, top=4, perCol=False, how="cont", eps=0):
  """how=cont: a bin scores the summed (d2h - mean) of its rows.
  how=br:  cut the labels into sqrt(n) best and the rest; a bin
           scores by how over-represented best is in it.
  eps>0:   keep every bin at least eps of the strongest, instead of
           a hard top-`top` cut."""
  bins = {b: 0 for b in xbins(data)}
  ds = sorted(((lab.d2h(r), r) for r in lab.rows), key=lambda z: z[0])
  if how == "br2":
    # both ways: each rest row is scored against best's middle, each
    # best row against rest's middle, and each side is divided by its
    # own size so the two groups weigh the same.  Lower = more best.
    import statistics as sx
    nb = max(1, int(len(ds) ** .5))
    best = [r for _, r in ds[:nb]]; rest = [r for _, r in ds[nb:]]
    if not rest: rest = best
    mb = sx.median([lab.d2h(r) for r in best])
    mr = sx.median([lab.d2h(r) for r in rest])
    for at, lo, hi in bins:
      a = sum(lab.d2h(r) - mb for r in rest if within(r[at], lo, hi)) / len(rest)
      b = sum(lab.d2h(r) - mr for r in best if within(r[at], lo, hi)) / len(best)
      bins[(at, lo, hi)] = a + b      # rest pushes up, best pulls down
  elif how == "br":
    import math
    nb = max(1, int(math.sqrt(len(ds))))
    best = [r for _, r in ds[:nb]]; rest = [r for _, r in ds[nb:]]
    nr = len(rest) or 1
    for at, lo, hi in bins:
      inb = sum(1 for r in best if within(r[at], lo, hi))
      inr = sum(1 for r in rest if within(r[at], lo, hi))
      bins[(at, lo, hi)] = -(inb / nb - inr / nr)
  else:
    mu = sum(d for d, _ in ds) / len(ds)
    for d, row in ds:
      for at, lo, hi in bins:
        if within(row[at], lo, hi):
          bins[(at, lo, hi)] += d - mu
  bests = sorted(bins.items(), key=lambda z: z[1])
  # One value per attribute can be written, so a second bin of the same
  # attribute is not a second rule -- it is the first one contradicted.
  # `bests` is strongest-first, so keeping the first sighting of each
  # attribute keeps its best bin.  k rules are then really k changes.
  if perCol:
    seen = set()
    bests = [b for b in bests
             if not (b[0][0] in seen or seen.add(b[0][0]))]
  if eps:
    big = max(abs(v) for _, v in bests) or 1
    bests = [b for b in bests if b[1] < 0 and abs(b[1]) >= eps * big][:12]
  else:
    bests = bests[:top]
  BINS.setdefault(f"{how}.{'eps' if eps else 'top'}", []).append(len(bests))
  if not bests: bests = sorted(bins.items(), key=lambda z: z[1])[:top]
  val = {}
  for (at, lo, hi), _ in bests:
    if lo == hi:
      val[(at, lo, hi)] = lo
    else:
      vs = sorted(r[at] for r in lab.rows if within(r[at], lo, hi))
      val[(at, lo, hi)] = (vs[len(vs) // 2] if vs else
                           (lo if lo != -BIG else hi))
  def plan(row, k):
    new = row[:]
    for (at, lo, hi), _ in bests:
      if not within(new[at], lo, hi):
        new[at] = val[(at, lo, hi)]
    return new
  return plan

# tabicl's wrapper, with LightGBM as the scorer: same 8 candidate
# moves per row, same referee -- only the model that picks differs.
# Isolates "a strong tabular regressor in the loop" from "foundation
# model priors".
def lgbm(data, lab):
  import numpy as np, lightgbm as lgb
  codes = {c.at: {v: j for j, v in enumerate(c.has)}
           for c in data.x if isa(c, Sym)}
  def enc(c, v):
    if v == "?": return c.mu if isa(c, Num) else -1
    return v if isa(c, Num) else codes[c.at].get(v, -1)
  X = lambda rows: np.array([[enc(c, r[c.at]) for c in data.x]
                             for r in rows], dtype=float)
  m = lgb.LGBMRegressor(verbose=-1, n_jobs=1, random_state=1)
  m.fit(X(lab.rows), [lab.d2h(r) for r in lab.rows])
  goals = [mids(data, best(data, lab))] + sorted(lab.rows, key=lab.d2h)[:7]
  memo, g = {}, len(goals)
  def prep(rows, k):
    cands = [toward(data, r, goal, k) for r in rows for goal in goals]
    ys = m.predict(X(cands))
    for i, r in enumerate(rows):
      j = min(range(g), key=lambda j: ys[i * g + j])
      memo[id(r)] = cands[i * g + j]
  def plan(row, k):
    if id(row) not in memo: prep([row], k)
    return memo[id(row)]
  plan.prep = prep
  return plan

CHEAP = {"random": (randk, k4or8), "alves": (alves, k4or8),
         "xtree": (xtree, lambda d: len(d.x))}

def line(res):
  return " ".join(f"{p}:{g:.4f}:{k:.2f}:{d:.4f}:{t:.3f}"
                  for p, (g, k, d, t) in res.items())

if __name__ == "__main__":
  f = os.path.expanduser(sys.argv[1])
  mode = sys.argv[2] if len(sys.argv) > 2 else "enuf"
  data = Tbl(csv(f))
  name = "/".join(f.split("/")[-2:])[:-4]
  res = (shootout(data, {f"enuf{t}": ((lambda t: lambda d, l: enuf(d, l, t))(t),
                                      lambda d: 99) for t in (2, 4, 6, 8)},
                  labels=45)
         if mode == "ksweep" else
         shootout(data, {f"enuf{t}":
                         ((lambda t: lambda d, l: enuf(d, l, t, True))(t),
                          lambda d: 99) for t in (2, 4, 6, 8)}, labels=45)
         if mode == "ksweep1" else
         shootout(data, {"enuf":
                         ((lambda d, l: enuf(d, l, 4, True, "cont", .1)),
                          lambda d: 99)}, labels=45)
         if mode == "enuf" else
         shootout(data, {
           "cont.top": ((lambda d, l: enuf(d, l, 4, True)), lambda d: 4),
           "cont.eps": ((lambda d, l: enuf(d, l, 4, True, "cont", .1)),
                        lambda d: 99),
           "br.top":   ((lambda d, l: enuf(d, l, 4, True, "br")),
                        lambda d: 4),
           "br.eps":   ((lambda d, l: enuf(d, l, 4, True, "br", .1)),
                        lambda d: 99),
           "br2.top":  ((lambda d, l: enuf(d, l, 4, True, "br2")),
                        lambda d: 4),
           "br2.eps":  ((lambda d, l: enuf(d, l, 4, True, "br2", .1)),
                        lambda d: 99)}, labels=45)
         if mode == "enuf2" else
         shootout(data, {"tabicl": (tabicl, k4or8)})
         if mode == "tabicl" else
         shootout(data, {"nsga3": (nsga3, k4or8)})
         if mode == "nsga3" else
         shootout(data, {"dice": (N._dice, k4or8)})
         if mode == "dice" else
         shootout(data, {"revise": (N._revise, lambda d: len(d.x))})
         if mode == "revise" else
         shootout(data, {"sa": (sa, k4or8)})
         if mode == "sa" else
         shootout(data, {"lgbm": (lgbm, k4or8)})
         if mode == "lgbm" else shootout(data, CHEAP))
  print(name, len(data.x), line(res),
        " ".join(f"bins.{k}:{sum(v)/len(v):.2f}" for k, v in sorted(BINS.items())),
        flush=True)
