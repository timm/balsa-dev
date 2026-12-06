#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
slope: active learning. Label a few rows, then rank the rest by
a tester built from those labels (e.g. 1nn). Columns, tables and
labels come from data.py. Options: see about.py.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
"""
from bisect import bisect_left, bisect_right
from random import choice, random, sample, seed
from data import *

# column extras: what DE needs from a column
def mutate4Num(i, a, m, b, c):         # DE: a + f(m-a) + f(b-c), 3 sd clip
  if "?" in (a, m, b, c): return a
  v = a + the.f * (m - a) + the.f * (b - c)
  return max(i.mu - 3 * i.sd(), min(i.mu + 3 * i.sd(), v))

def mutate4Sym(i, a, m, b, c):         # DE on symbols: one of two donors
  return choice([b, c])

methods(globals())                     # mutate4Num -> Num.mutate, ...

# acquire ---------------------------------------------------------------
# Trainers: given the train rows, return their Labels.
def acquireRand(data, train):          # random rows from the pool
  pool = sample(train, min(the.pool, len(train)))
  return clone(data, pool[:the.budget - the.check], Labels)

# Label warm random rows, then the pool row nearest best, far from rest.
def acquireBestRest(data, train):
  pool = sample(train, min(the.pool, len(train)))
  lab = clone(data, [pool.pop() for _ in range(the.warm)], Labels)
  while len(lab.rows) < the.budget - the.check and pool:
    rows = sorted(lab.rows, key=lab.d2h)
    n = int(len(rows) ** the.bexp)
    b, r = mids(data, rows[:n]), mids(data, rows[n:])
    pool.sort(key=lambda x: data.distx(x,r) - data.distx(x,b))
    lab.add(pool.pop())
  return lab

# Testers: given the Labels, return a guesser, row -> guessed d2h.
def nn(data, lab):                     # 1nn: the nearest label's d2h
  return lambda r: lab.d2h(data.nearest(lab.rows, r))

# Rank test by guesses; label the top few (the last of the budget) and
# return the best. Graded on all y: 100 = best row, 0 = average.
def optimize(data, train, test, trainer=acquireBestRest, tester=nn):
  lab = trainer(data, train)
  top = sorted(test, key=tester(data, lab))[:the.check]
  for r in top: lab.add(r)
  y = data.disty(min(top, key=lab.d2h))
  ys = [data.disty(r) for r in data.rows]
  lo, mu = min(ys), sum(ys) / len(ys)
  return 100 * (1 - (y - lo) / (mu - lo + 1E-32))

# plan ------------------------------------------------------------------
# DE current-to-best: a + f(mid-a) + f(b-c), each attr with chance cf.
# mid = best labels' centroid; b,c = two best labels. Nums clip at 3 sd.
def mutate(data, a, mid, b, c):        # Storn: at least one attr changes
  new, must = a[:], choice(data.x)
  for col in data.x:
    if col is must or random() < the.cf:
      j = col.at
      new[j] = col.mutate(a[j], mid[j], b[j], c[j])
  return new

# Planner: from the labels, build row -> the best of the.cands mutants
# (nearest to guessed gain 1, change 0). Labels are sorted once.
def planner(data, lab):
  bs = best(data, lab)
  mid, guess = mids(data, bs), nn(data, lab)
  def plan(row):
    y0 = guess(row)
    def score(new):
      return ((1 - (y0 - guess(new)))**2 + data.distx(row, new)**2) ** .5
    return min((mutate(data, row, mid, *sample(bs, 2))
                for _ in range(the.cands)), key=score)
  return plan

# Planners: from the labels, build (row, k) -> row with <= k changes.
def best(data, lab):                   # the top labelled rows
  n = max(2, int(len(lab.rows) ** the.bexp))
  return sorted(lab.rows, key=lab.d2h)[:n]

def toward(data, row, goal, k):        # copy goal's k most different x
  cols = sorted(data.x, key=lambda c: -c.distx(row[c.at], goal[c.at]))
  new = row[:]
  for c in cols[:k]: new[c.at] = goal[c.at]
  return new

def topk(data, lab):                   # toward the best labels' centroid
  mid = mids(data, best(data, lab))
  return lambda row, k: toward(data, row, mid, k)

def nbn(data, lab):                    # toward the nearest best label
  bs = best(data, lab)
  return lambda row, k: toward(data, row, data.nearest(bs, row), k)

# Alves-style: keep each x inside the best labels' range; the k
# columns farthest outside go to the nearest edge (syms: to the mode).
def alves(data, lab):
  cols = clone(data, best(data, lab)).cols
  def gap(c, v):                       # how far v sits outside c's range
    b = cols[c.at]
    if v == "?" or not b.n: return 0
    if isa(c, Sym): return v not in b.has
    edge = b.lo if v < b.lo else b.hi if v > b.hi else v
    return c.distx(v, edge)
  def plan(row, k):
    new = row[:]
    bad = sorted((c for c in data.x if gap(c, row[c.at]) > 0),
                 key=lambda c: -gap(c, row[c.at]))
    for c in bad[:k]:
      b, v = cols[c.at], row[c.at]
      new[c.at] = b.mid() if isa(c, Sym) else min(b.hi, max(b.lo, v))
    return new
  return plan

# Referee for one row: new -> true d2h of new's nearest test row, among
# the.near sampled once (so old and new share neighbours); never row.
def referee(data, test, row):
  near = sample(test, min(the.near, len(test)))
  near = [t for t in near if t is not row]
  return lambda new: data.disty(data.nearest(near, new))

def oracle(data, test, row, new): return referee(data, test, row)(new)

# misc ------------------------------------------------------------------

def spearman(xs, ys):                  # rank correlation; ties averaged
  def ranks(vs):
    s, r = sorted(range(len(vs)), key=lambda k: vs[k]), [0] * len(vs)
    i = 0
    while i < len(s):
      j = i
      while j + 1 < len(s) and vs[s[j + 1]] == vs[s[i]]: j += 1
      for k in s[i:j + 1]: r[k] = (i + j) / 2
      i = j + 1
    return r
  a, b = ranks(xs), ranks(ys)
  ma, mb = sum(a) / len(a), sum(b) / len(b)
  sab = sum((x - ma) * (y - mb) for x, y in zip(a, b))
  saa, sbb = sum((x-ma)**2 for x in a), sum((y-mb)**2 for y in b)
  return sab / ((saa * sbb) ** .5 + 1E-32)

def same(xs, ys):                      # Cliff's delta and KS: no gap
  ys, n, m = sorted(ys), len(xs), len(ys)
  cliff = abs(sum(bisect_left(ys, x) - (m - bisect_right(ys, x))
                  for x in xs)) / (n * m)
  xs = sorted(xs)
  ks = max(abs(bisect_right(xs, v) / n - bisect_right(ys, v) / m)
           for v in xs + ys)
  return cliff <= .195 and ks <= 1.36 * ((n + m) / (n * m)) ** .5

def rank(d, reverse=False):            # {k: nums} -> {k: 1,2,..}; a new
  out, pool, r = {}, None, 1           # rank when not same() as the pool
  for k, xs in sorted(d.items(), key=lambda kv: sorted(kv[1])[
                      len(kv[1]) // 2], reverse=reverse):
    if pool and not same(pool, xs): r, pool = r + 1, None
    pool = (pool or []) + list(xs); out[k] = r
  return out

def xval(rows, m=5):                   # m x 2: each half trains, tests
  for _ in range(m):
    xs = sample(rows, len(rows))
    yield xs[1::2], xs[::2]
    yield xs[::2], xs[1::2]

# start ----------------------------------------------------------------
if __name__ == "__main__": print(about.__doc__)
