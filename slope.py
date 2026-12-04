#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
slope: active learning. Label a few rows, then rank the rest by
an oracle built from those labels (e.g. 1nn).
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license

Options:
  seed=1234567891   random number seed
  p=2               Minkowski exponent for x-distance
  warm=4            random labels to start
  budget=50         labels in all
  check=5           labels spent checking the top of the test set
  pool=256          unlabelled rows to choose from
  bexp=.5           best = top (labelled rows)^bexp
  file=~/gits/moot/optimize/misc/auto93.csv
"""
import re, sys, traceback
from math import exp, inf, log
from random import sample, seed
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
  def mid(i): return i.mu
  def div(i):                          # sd, as a share of the range
    return 0 if i.n <= 1 else (i.m2/(i.n-1))**.5 / (i.hi-i.lo+1E-32)
  def norm(i, v):                      # logistic of z ~ normal cdf
    if v == "?": return v
    sd = (i.m2 / (i.n - 1)) ** .5 if i.n > 1 else 0
    return 1 / (1 + exp(-1.7 * max(-3, min(3, (v-i.mu)/(sd+1E-32)))))
  def distx(i, a, b):                  # 0..1; ? is far from anything
    if a == b == "?": return 1
    a, b = i.norm(a), i.norm(b)
    a = a if a != "?" else b < .5
    b = b if b != "?" else a < .5
    return abs(a - b)

class Sym(Box):
  def __init__(i, txt=" ", at=0): i.at, i.txt, i.n, i.has = at,txt,0,{}
  def add(i, v):
    if v != "?": i.n += 1; i.has[v] = 1 + i.has.get(v, 0)
  def mid(i): return max(i.has, key=i.has.get) if i.has else "?"
  def div(i):                          # entropy
    return -sum(c/i.n * log(c/i.n, 2) for c in i.has.values() if c>0)
  def norm(i, v): return v
  def distx(i, a, b): return 1 if a == b == "?" else a != b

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

def clone(data, rows=[]): return Tbl([[c.txt for c in data.cols]]+rows)

def mids(data, rows): return [c.mid() for c in clone(data, rows).cols]

# acquire ---------------------------------------------------------------
# Label warm random rows, then the pool row nearest best, far from rest.
def acquire(data, train, smart=True):
  pool = sample(train, min(the.pool, len(train)))
  if not smart: return pool[:the.budget - the.check]
  lab = [pool.pop() for _ in range(the.warm)]
  while len(lab) < the.budget - the.check and pool:
    lab.sort(key=lambda r: data.disty(r))
    n = int(len(lab) ** the.bexp)
    b, r = mids(data, lab[:n]), mids(data, lab[n:])
    pool.sort(key=lambda x: data.distx(x,r) - data.distx(x,b))
    lab.append(pool.pop())
  return lab

# Oracles: given the labels, return a guesser, row -> guessed d2h.
def nn(data, lab):                     # 1nn: the nearest label's d2h
  return lambda r: data.disty(data.nearest(lab, r))

# Rank test by guesses, check the top few. 100 = best row, 0 = average.
def optimize(data, train, test, oracle=nn, smart=True):
  guess = oracle(data, acquire(data, train, smart))
  top = sorted(test, key=guess)
  y = min(data.disty(r) for r in top[:the.check])
  ys = [data.disty(r) for r in data.rows]
  lo, mu = min(ys), sum(ys) / len(ys)
  return 100 * (1 - (y - lo) / (mu - lo + 1E-32))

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

def minkowski(vs):
  d, n = 0, 0
  for v in vs: n, d = n + 1, d + v ** the.p
  return (d / max(n, 1)) ** (1 / the.p)

# --x runs test_x() (seed reset first); --k v sets the.k = v.
def cli(args):
  while args:
    k = args.pop(0).lstrip("-")
    if fn := globals().get(f"test_{k}"): seed(the.seed); fn()
    elif k in the: the[k] = thing(args.pop(0))
    else: print(f"?? unknown: {k}", file=sys.stderr)

# tests ----------------------------------------------------------------

def test_the():                        # help text parsed to numbers
  print(the); assert isa(the.seed, int) and isa(the.bexp, float)

def test_csv():                        # every row as wide as the header
  rows = list(csv(the.file))
  for row in rows[:5]: print(row)
  assert all(len(row) == len(rows[0]) for row in rows)

def test_data():                       # running means == plain means
  data = Tbl(csv(the.file))
  for c in data.x + data.y: print(c)
  for c in data.cols:
    if isa(c, Num):
      vs = [r[c.at] for r in data.rows if r[c.at] != "?"]
      assert abs(c.mu - sum(vs) / len(vs)) < 1E-6

def test_disty():                      # best rows first, worst last
  data = Tbl(csv(the.file))
  rows = sorted(data.rows, key=data.disty)
  print([c.txt for c in data.cols])
  for r in rows[:3]: print(say(data.disty(r)), r)
  print("..")
  for r in rows[-3:]: print(say(data.disty(r)), r)
  assert data.disty(rows[0]) < data.disty(rows[-1])

def test_dist():                       # distx: a metric, but d(?,?)=1
  data = Tbl(csv(the.file))
  d = data.distx
  for _ in range(1000):
    a, b, c = sample(data.rows, 3)
    if "?" not in a: assert d(a, a) == 0
    assert 1 >= d(a, b) >= 0 and abs(d(a, b) - d(b, a)) < 1E-9
    assert d(a, c) <= d(a, b) + d(b, c) + 1E-9
  print("metric ok: 1000 triangles")

ARMS = {"acquire": (nn, True), "random ": (nn, False)}

def test_run():                        # 5x2, every arm on the same folds
  data, out = Tbl(csv(the.file)), {arm: [] for arm in ARMS}
  for _ in range(5):
    rows = sample(data.rows, len(data.rows))
    for test, train in [(rows[::2], rows[1::2]), (rows[1::2], rows[::2])]:
      for arm, (oracle, smart) in ARMS.items():
        seed(the.seed + len(out[arm]))       # same pool for every arm
        out[arm] += [optimize(data, train, test, oracle, smart)]
  for arm, ws in out.items():
    print(arm, f"{sum(ws)/len(ws):5.1f}", *[f"{w:.0f}" for w in ws])
    assert all(w <= 100 for w in ws)   # nothing beats the best row

def test_all():                        # all tests; 1-line report per crash
  keep, fails, n = dict(the), 0, 0
  for k, fn in list(globals().items()):
    if k.startswith("test_") and fn is not test_all:
      the.update(keep); seed(the.seed); n += 1
      try: fn()
      except Exception as e:
        fails += 1
        f = traceback.extract_tb(e.__traceback__)[-1]
        print(f"!! {k}: {type(e).__name__} {e} @ {f.lineno}: {f.line}")
  assert n > 0
  print(f"# {n - fails}/{n} passed"); sys.exit(fails)

# start ----------------------------------------------------------------
the = Box(**{k: thing(v) for k,v in re.findall(r"(\w+)=(\S+)",__doc__)})

if __name__ == "__main__": cli(sys.argv[1:])
