#!/usr/bin/env python3 -B
"""ezcells.py: approx nearest neighbor via 3-d hash cells, one Tbl per cell
(c) 2026 Tim Menzies, MIT license

Options:
  -s some=64   rows sampled to pick pivots, bin cuts
  -b bins=10   bins per axis
  -f far=.9    "far" = this percentile of distance
  -k k=10      cells shortlisted in 3-d, then checked with real dist
  -p p=2       distance exponent"""
import re, sys, random, bisect, heapq
from math import inf, exp

class Box(dict): # a dict, with dot access too
  __getattr__, __setattr__ = dict.get, dict.__setitem__

def coerce(s):
  try: return int(s)
  except ValueError:
    try: return float(s)
    except ValueError: return s.strip()

the = Box({k: coerce(v) for k, v in re.findall(r"(\w+)=(\S+)", __doc__)})

# data -------------------------------------------------------------------
class Num(Box):
  def __init__(i, txt=" ", at=0):
    i.at, i.txt, i.n, i.mu, i.m2, i.lo, i.hi = at, txt, 0, 0, 0, inf, -inf
  def add(i, v):
    if v != "?":
      i.n += 1; d = v - i.mu; i.mu += d / i.n; i.m2 += d * (v - i.mu)
      i.lo, i.hi = min(v, i.lo), max(v, i.hi)
    return v
  def mid(i): return i.mu if i.n else "?"
  def sd(i): return 0 if i.n <= 1 else (i.m2 / (i.n - 1)) ** .5
  def norm(i, v):                    # logistic of z ~ normal cdf
    if v == "?": return v
    z = (v - i.mu) / (i.sd() + 1E-32)
    return 1 / (1 + exp(-1.7 * max(-3, min(3, z))))
  def distx(i, a, b):                # 0..1; ? is far from anything
    if a == b == "?": return 1
    a, b = i.norm(a), i.norm(b)
    a = a if a != "?" else b < .5
    b = b if b != "?" else a < .5
    return abs(a - b)

class Sym(Box):
  def __init__(i, txt=" ", at=0): i.at, i.txt, i.n, i.has = at, txt, 0, {}
  def add(i, v):
    if v != "?": i.n += 1; i.has[v] = 1 + i.has.get(v, 0)
    return v
  def mid(i): return max(i.has, key=i.has.get) if i.has else "?"
  def distx(i, a, b): return 1 if a == b == "?" else a != b

class Cols(Box):
  def __init__(i, names):
    i.names = names
    i.all = [(Num if s[0].isupper() else Sym)(s, at) for at, s in enumerate(names)]
    i.x = [c for c in i.all if c.txt[-1] not in "+-!X"]

class Tbl(Box):
  def __init__(i, rows=()):
    i.rows, i.cols, i.center = [], None, None
    for r in rows: i.add(r)
  def add(i, row):
    if not i.cols: i.cols = Cols(row); return
    i.center = None
    i.rows += [[c.add(row[c.at]) for c in i.cols.all]]
  def clone(i, rows=()): return Tbl([i.cols.names, *rows])
  def mids(i):
    if i.center is None: i.center = [c.mid() for c in i.cols.all]
    return i.center
  def distx(i, r1, r2):
    d = sum(c.distx(r1[c.at], r2[c.at]) ** the.p for c in i.cols.x)
    return (d / len(i.cols.x)) ** (1 / the.p)

# index ------------------------------------------------------------------
class Cells(Box):
  def __init__(i, tbl):
    i.tbl, i.cells, i.xyz = tbl, {}, {}
    some = random.sample(tbl.rows, min(the.some, len(tbl.rows)))
    i.piv = [random.choice(some)]
    while len(i.piv) < 4: i.piv += [i.far(some, i.piv)]
    i.c = [tbl.distx(a, b) or 1E-32 for a, b in zip(i.piv, i.piv[1:])]
    P = [i.proj(r) for r in some]
    i.cuts = [cuts(sorted(p[j] for p in P)) for j in range(3)]
    for r in tbl.rows: i.add(r)

  def far(i, rows, ps):
    s = sorted(rows, key=lambda r: sum(i.tbl.distx(r, p) for p in ps))
    return s[int(the.far * (len(s) - 1))]

  def proj(i, r):                    # cosine rule on 3 pivot pairs
    d = [i.tbl.distx(r, p) for p in i.piv]
    return [(d[j]**2 + i.c[j]**2 - d[j+1]**2) / (2 * i.c[j]) for j in range(3)]

  def add(i, r):
    p = i.proj(r); k = tuple(bisect.bisect(c, x) for c, x in zip(i.cuts, p))
    i.cells.setdefault(k, i.tbl.clone()).add(r)
    for n, x in zip(i.xyz.setdefault(k, [Num(), Num(), Num()]), p): n.add(x)

  def near(i, t, k=None):            # k-NN of cells in 3-d, then 1-NN by dist
    p = i.proj(t)
    gap = lambda c: sum((a - n.mu) ** 2 for a, n in zip(p, i.xyz[c]))
    ks = heapq.nsmallest(k or the.k, i.xyz, key=gap)
    return min((i.cells[c].mids() for c in ks), key=lambda m: i.tbl.distx(t, m))

def cuts(a): return [a[len(a) * m // the.bins] for m in range(1, the.bins)]

# main -------------------------------------------------------------------
def csv(f):
  with open(f) as fp:
    for s in fp:
      if s := s.strip(): yield [coerce(x) for x in s.split(",")]

def eg_test(f="moot/classify/letter.csv", n=100):
  rows = list(csv(f)); tbl = Tbl([rows[0]]); body = rows[1:]
  random.shuffle(body)
  for r in body[n:]: tbl.add(r)
  idx, win = Cells(tbl), 0
  for t in body[:n]:
    d = tbl.distx(t, idx.near(t))
    win += sum(tbl.distx(t, r) < d for r in tbl.rows) / len(tbl.rows) <= .01
  print(f"{f}: {len(idx.cells)} cells, win {win}/{n}")

if __name__ == "__main__":
  random.seed(1)
  eg_test(*sys.argv[1:2])

