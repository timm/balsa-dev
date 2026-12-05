#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
slope: active learning. Label a few rows, then rank the rest by
a tester built from those labels (e.g. 1nn).
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license

Options:
  seed=1234567891   random number seed
  p=2               Minkowski exponent for x-distance
  warm=4            random labels to start
  budget=50         labels in all
  check=5           labels spent checking the top of the test set
  pool=256          unlabelled rows to choose from
  bexp=.5           best = top (labelled rows)^bexp
  cf=.5             plan: chance each attribute is changed
  f=.5              plan: step size
  cands=32          plan: mutants tried per row
  near=128          oracle: test rows searched for a neighbour
  leaf=4            tree: fewest rows in a leaf
  file=~/gits/moot/optimize/misc/auto93.csv
"""
import re, sys
from bisect import bisect_left, bisect_right
from math import exp, inf, log
from random import choice, random, sample, seed
from os.path import expanduser

class Box(dict):                       # a dict, with dot access too
  __getattr__, __setattr__ = dict.get, dict.__setitem__
  def __repr__(i): return type(i).__name__ + say(dict(i))

# data ------------------------------------------------------------------
# Upper = Num, else Sym. Ends: + - goal, ! class, X skip. ? = unknown.
class Num(Box):
  def __init__(i, txt=" ", at=0):
    i.at, i.txt, i.n, i.mu, i.m2, i.lo, i.hi = at,txt,0,0,0,inf,-inf
    i.goal = txt[-1] != "-"
  def add(i, v):
    if v != "?":
      i.n += 1; d = v - i.mu; i.mu += d / i.n; i.m2 += d * (v - i.mu)
      i.lo, i.hi = min(v, i.lo), max(v, i.hi)
    return v
  def sub(i, o):                       # i minus o (o's values were in i)
    u = Num(i.txt, i.at); u.n, u.lo, u.hi = i.n - o.n, i.lo, i.hi
    if u.n > 0:
      u.mu = (i.n * i.mu - o.n * o.mu) / u.n
      u.m2 = max(0, i.m2 - o.m2 - o.n * u.n / i.n * (o.mu - u.mu) ** 2)
    return u
  def cuts(i, rows, y):                # (score, col, v): x <= v goes left
    ys, left = Num(), Num()
    xy = sorted((r[i.at], ys.add(y(r))) for r in rows if r[i.at] != "?")
    for j, (x, v) in enumerate(xy[:-1]):
      left.add(v)
      if x != xy[j + 1][0] and min(left.n, ys.n - left.n) >= the.leaf:
        right = ys.sub(left)
        yield left.n * left.sd() + right.n * right.sd(), i, x
  def mid(i): return i.mu
  def sd(i): return 0 if i.n <= 1 else (i.m2 / (i.n - 1)) ** .5
  def div(i): return i.sd() / (i.hi - i.lo + 1E-32)  # sd, share of range
  def norm(i, v):                      # logistic of z ~ normal cdf
    if v == "?": return v
    z = (v - i.mu) / (i.sd() + 1E-32)
    return 1 / (1 + exp(-1.7 * max(-3, min(3, z))))
  def distx(i, a, b):                  # 0..1; ? is far from anything
    if a == b == "?": return 1
    a, b = i.norm(a), i.norm(b)
    a = a if a != "?" else b < .5
    b = b if b != "?" else a < .5
    return abs(a - b)
  def mutate(i, a, m, b, c):           # DE: a + f(m-a) + f(b-c), 3 sd clip
    if "?" in (a, m, b, c): return a
    v = a + the.f * (m - a) + the.f * (b - c)
    return max(i.mu - 3 * i.sd(), min(i.mu + 3 * i.sd(), v))

class Sym(Box):
  def __init__(i, txt=" ", at=0): i.at, i.txt, i.n, i.has = at,txt,0,{}
  def add(i, v):
    if v != "?": i.n += 1; i.has[v] = 1 + i.has.get(v, 0)
    return v
  def cuts(i, rows, y):                # (score, col, v): x == v goes left
    ys, has = Num(), {}
    for r in rows:
      if r[i.at] != "?": has.setdefault(r[i.at], Num()).add(ys.add(y(r)))
    for v, left in has.items():
      if min(left.n, ys.n - left.n) >= the.leaf:
        right = ys.sub(left)
        yield left.n * left.sd() + right.n * right.sd(), i, v
  def mid(i): return max(i.has, key=i.has.get) if i.has else "?"
  def div(i):                          # entropy
    return -sum(c/i.n * log(c/i.n, 2) for c in i.has.values() if c>0)
  def norm(i, v): return v
  def distx(i, a, b): return 1 if a == b == "?" else a != b
  def mutate(i, a, m, b, c): return choice([b, c])

class Tbl(Box):
  def __init__(i, rows):
    rows = iter(rows)
    i.cols = [(Num if s[0].isupper() else Sym)(s, at)
              for at, s in enumerate(next(rows))]
    i.x = [c for c in i.cols if c.txt[-1] not in "+-!X"]
    i.y = [c for c in i.cols if c.txt[-1] in "+-"]
    i.rows = [i.add(row) for row in rows]
  def add(i, row):
    for c in i.cols: c.add(row[c.at])
    return row
  def distx(i, r1, r2):
    return minkowski(c.distx(r1[c.at], r2[c.at]) for c in i.x)
  def nearest(i, rows, row):
    return min(rows, key=lambda r: i.distx(row, r))
  def disty(i, row):                   # to heaven: 0 = best
    return minkowski(abs(c.norm(row[c.at]) - c.goal) for c in i.y
                     if row[c.at] != "?")
  def win(i, d):                       # a d2h as win: 0 average, 1 best
    if i.ylo is None:
      ys = [i.disty(r) for r in i.rows]
      i.ylo, i.ymu = min(ys), sum(ys) / len(ys)
    return (i.ymu - d) / (i.ymu - i.ylo + 1E-32)

def clone(data, rows=[]): return Tbl([[c.txt for c in data.cols]]+rows)

def mids(data, rows): return [c.mid() for c in clone(data, rows).cols]

# tree ------------------------------------------------------------------
def goes(col, v, x):                   # does x go left at cut (col, v)?
  return x == "?" or (x <= v if isa(col, Num) else x == v)

# Regression tree on y(row): each node takes the cut (any x column)
# with the least size-weighted sd of y. Stops when no cut leaves
# the.leaf rows a side. A leaf keeps its rows.
class Tree(Box):
  def __init__(i, data, rows, y):
    i.rows, i.ys = rows, Num()
    for r in rows: i.ys.add(y(r))
    cut = min((c for col in data.x for c in col.cuts(rows, y)),
              key=lambda c: c[0], default=None)
    if cut:
      _, i.col, i.v = cut
      i.yes = Tree(data, [r for r in rows if i.left(r)], y)
      i.no  = Tree(data, [r for r in rows if not i.left(r)], y)
  def left(i, row): return goes(i.col, i.v, row[i.col.at])
  def leaf(i, row):
    return i if not i.col else (i.yes if i.left(row) else i.no).leaf(row)
  def leaves(i, path=()):              # (cuts that lead here, leaf)
    if not i.col: yield path, i; return
    yield from i.yes.leaves(path + ((i.col, i.v, True),))
    yield from i.no.leaves(path + ((i.col, i.v, False),))
  def show(i, lvl=0, pre="all"):
    print(f"{i.ys.mu:.2f} {i.ys.n:4}  {'|  ' * lvl}{pre}")
    if i.col:
      lt, gt = ("<=", ">") if isa(i.col, Num) else ("==", "!=")
      i.yes.show(lvl + 1, f"{i.col.txt} {lt} {say(i.v)}")
      i.no.show(lvl + 1, f"{i.col.txt} {gt} {say(i.v)}")

# labels ----------------------------------------------------------------
# RULE: method code sees y only through Labels: built from labelled rows,
# y scaled by them alone; asking an unlabelled row's y is an error.
# Evaluators (referee, scores) may use data.disty: they see all y.
class Labels(Box):
  def __init__(i, data, rows=()):
    i.tbl, i.rows, i.ids = clone(data), [], set()
    for r in rows: i.add(r)
  def add(i, row):
    i.tbl.add(row); i.rows.append(row); i.ids.add(id(row)); return row
  def y(i, row):
    assert id(row) in i.ids, "y of an unlabelled row"
    return i.tbl.disty(row)

# acquire ---------------------------------------------------------------
# Trainers: given the train rows, return their Labels.
def acquireRand(data, train):          # random rows from the pool
  pool = sample(train, min(the.pool, len(train)))
  return Labels(data, pool[:the.budget - the.check])

# Label warm random rows, then the pool row nearest best, far from rest.
def acquireBestRest(data, train):
  pool = sample(train, min(the.pool, len(train)))
  lab = Labels(data, [pool.pop() for _ in range(the.warm)])
  while len(lab.rows) < the.budget - the.check and pool:
    rows = sorted(lab.rows, key=lab.y)
    n = int(len(rows) ** the.bexp)
    b, r = mids(data, rows[:n]), mids(data, rows[n:])
    pool.sort(key=lambda x: data.distx(x,r) - data.distx(x,b))
    lab.add(pool.pop())
  return lab

# Testers: given the Labels, return a guesser, row -> guessed d2h.
def nn(data, lab):                     # 1nn: the nearest label's d2h
  return lambda r: lab.y(data.nearest(lab.rows, r))

# Rank test by guesses; label the top few (the last of the budget) and
# return the best. Graded on all y: 100 = best row, 0 = average.
def optimize(data, train, test, trainer=acquireBestRest, tester=nn):
  lab = trainer(data, train)
  top = sorted(test, key=tester(data, lab))[:the.check]
  for r in top: lab.add(r)
  y = data.disty(min(top, key=lab.y))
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
  return sorted(lab.rows, key=lab.y)[:n]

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

# XTREE-lite: a tree on the labels; jump to the better leaf (lower mean
# d2h) whose cuts the row breaks least; give the first k broken columns
# that leaf's mid values.
def xtree(data, lab):
  tree = Tree(data, lab.rows, lab.y)
  leaves = list(tree.leaves())
  def broken(row, path):               # columns whose cuts row fails
    out = {}
    for col, v, yes in path:
      if goes(col, v, row[col.at]) != yes: out[col.at] = col
    return list(out.values())
  def plan(row, k):
    here, new = tree.leaf(row).ys.mu, row[:]
    ok = [(len(broken(row, p)), l.ys.mu, p, l) for p, l in leaves
          if l.ys.mu < here]
    if ok:
      _, _, path, leaf = min(ok, key=lambda t: t[:2])
      cols = clone(data, leaf.rows).cols
      for col in broken(row, path)[:k]:
        if cols[col.at].n: new[col.at] = cols[col.at].mid()
    return new
  return plan

# Alves-style: keep each x inside the best labels' range; the k
# columns farthest outside go to the nearest edge (syms: to the mode).
def ranges(data, lab):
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

def k4or8(data): return 4 if len(data.x) <= 11 else 8  # see slope_knee

# Referee for one row: new -> true d2h of new's nearest test row, among
# the.near sampled once (so old and new share neighbours); never row.
def referee(data, test, row):
  near = sample(test, min(the.near, len(test)))
  near = [t for t in near if t is not row]
  return lambda new: data.disty(data.nearest(near, new))

def oracle(data, test, row, new): return referee(data, test, row)(new)

# misc ------------------------------------------------------------------

isa = isinstance
def say(x):
  if   isa(x, float):          x = ("%.2f" % x).rstrip("0").rstrip(".")
  elif isa(x, (list, tuple)):  x = "[%s]" % ", ".join(map(say, x))
  if   isa(x, dict):  x = "{%s}"%" ".join(f":{k} {say(x[k])}" for k in x)
  return str(x)

def thing(s):
  for f in (int, float):
    try: return f(s)
    except ValueError: pass
  return {"True": True, "False": False}.get(s, s.strip())

def csv(file):
  with open(expanduser(file)) as f:
    for s in f:
      if s := s.strip(): yield [thing(x) for x in s.split(",")]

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

def minkowski(vs):
  d, n = 0, 0
  for v in vs: n, d = n + 1, d + v ** the.p
  return (d / max(n, 1)) ** (1 / the.p)

# start ----------------------------------------------------------------
the = Box(**{k: thing(v) for k,v in re.findall(r"(\w+)=(\S+)",__doc__)})

if __name__ == "__main__": print(__doc__)
