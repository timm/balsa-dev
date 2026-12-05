#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
nudge: plan from a few random labels (rnd:nudge). Label some rows at
random. To improve a row, move its k most different x values to the
centroid of the best labels. No model, no search.
usage: ./nudge.py [--key value ...] [--name ...]
  --name runs test_name(); --key value sets the.key; --all runs all.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license

Options:
  seed=1234567891   random number seed
  p=2               Minkowski exponent for distance
  budget=45         rows to label
  bexp=.5           best = top (labelled rows)^bexp
  near=128          referee: test rows searched for a neighbour
  file=~/gits/moot/optimize/misc/auto93.csv
"""
import re, sys, traceback
from math import exp
from random import sample, seed
from os.path import expanduser

class Box(dict):                       # a dict, with dot access too
  __getattr__, __setattr__ = dict.get, dict.__setitem__

# data ------------------------------------------------------------------
# Upper = Num, else Sym. Ends: + - goal, X skip. ? = unknown.
class Num(Box):
  def __init__(i, txt=" ", at=0):
    i.at, i.txt, i.n, i.mu, i.m2 = at, txt, 0, 0, 0
    i.goal = txt[-1] != "-"
  def add(i, v):
    if v != "?":
      i.n += 1; d = v - i.mu; i.mu += d / i.n; i.m2 += d * (v - i.mu)
    return v
  def mid(i): return i.mu
  def sd(i): return 0 if i.n <= 1 else (i.m2 / (i.n - 1)) ** .5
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

class Sym(Box):
  def __init__(i, txt=" ", at=0): i.at, i.txt, i.n, i.has = at,txt,0,{}
  def add(i, v):
    if v != "?": i.n += 1; i.has[v] = 1 + i.has.get(v, 0)
    return v
  def mid(i): return max(i.has, key=i.has.get) if i.has else "?"
  def distx(i, a, b): return 1 if a == b == "?" else a != b

class Tbl(Box):
  def __init__(i, rows):
    rows = iter(rows)
    i.names = next(rows)
    i.cols = [(Num if s[0].isupper() else Sym)(s, at)
              for at, s in enumerate(i.names)]
    i.x = [c for c in i.cols if c.txt[-1] not in "+-!X"]
    i.y = [c for c in i.cols if c.txt[-1] in "+-"]
    i.rows = [i.add(row) for row in rows]
  def add(i, row):
    for c in i.cols: c.add(row[c.at])
    return row
  def clone(i, rows=[]): return Tbl([i.names] + rows)
  def mids(i): return [c.mid() for c in i.cols]
  def distx(i, r1, r2):
    return minkowski(c.distx(r1[c.at], r2[c.at]) for c in i.x)
  def disty(i, row):                   # distance to heaven: 0 = best
    return minkowski(abs(c.norm(row[c.at]) - c.goal) for c in i.y
                     if row[c.at] != "?")

# plan ------------------------------------------------------------------
# Labels are a table of their own, so their y is scaled by them alone.
def labels(data, train):               # label random train rows
  return data.clone(sample(train, min(the.budget, len(train))))

def best(lab):                         # the top labelled rows
  n = max(2, int(len(lab.rows) ** the.bexp))
  return sorted(lab.rows, key=lab.disty)[:n]

def k4or8(data): return 4 if len(data.x) <= 11 else 8

def planner(data, lab):                # -> plan(row): row, k x's changed
  goal = lab.clone(best(lab)).mids()
  def plan(row, k=None):
    k = k4or8(data) if k is None else k
    far = sorted(data.x, key=lambda c: -c.distx(row[c.at], goal[c.at]))
    new = row[:]
    for c in far[:k]: new[c.at] = goal[c.at]
    return new
  return plan

# judge -----------------------------------------------------------------
# Only the judge sees every y. A plan is a new row, so score it by the
# true d2h of its nearest real test row; same neighbours before, after.
def referee(data, test, row):
  near = [t for t in sample(test, min(the.near, len(test)))
          if t is not row]
  return lambda r: data.disty(min(near, key=lambda t: data.distx(r, t)))

def xval(rows, m=5):                   # m x 2: each half trains, tests
  for _ in range(m):
    xs = sample(rows, len(rows))
    yield xs[1::2], xs[::2]
    yield xs[::2], xs[1::2]

def gain(data, k=None, n=100):         # mean win gain; 1 = average->best
  ys = [data.disty(r) for r in data.rows]
  room, out, m = sum(ys) / len(ys) - min(ys), 0, 0
  for train, test in xval(data.rows):
    plan = planner(data, labels(data, train))
    for r in sample(test, min(n, len(test))):
      ref = referee(data, test, r)
      out += (ref(r) - ref(plan(r, k))) / (room + 1E-32); m += 1
  return out / m

# misc ------------------------------------------------------------------
def thing(s):
  for f in (int, float):
    try: return f(s)
    except ValueError: pass
  return s.strip()

def csv(file):
  with open(expanduser(file)) as f:
    for s in f:
      if s := s.strip(): yield [thing(x) for x in s.split(",")]

def minkowski(vs):
  d, n = 0, 0
  for v in vs: n, d = n + 1, d + v ** the.p
  return (d / max(n, 1)) ** (1 / the.p)

def cli(args):                         # --x runs test_x; --k v sets the.k
  while args:
    k = args.pop(0).lstrip("-")
    if fn := globals().get(f"test_{k}"): seed(the.seed); fn()
    elif k in the: the[k] = thing(args.pop(0))
    else: print(f"?? unknown: {k}", file=sys.stderr)

the = Box(**{k: thing(v) for k,v in re.findall(r"(\w+)=(\S+)",__doc__)})

# tests -----------------------------------------------------------------
def test_the():                        # help text parsed to numbers
  assert the.budget == 45 and the.bexp == .5 and the.p == 2
  print(dict(the))

def test_csv():                        # every row as wide as the header
  rows = list(csv(the.file))
  assert len(rows) > 1 and all(len(r) == len(rows[0]) for r in rows)
  print(rows[0], len(rows) - 1, "rows")

def test_data():                       # running mean == plain mean
  data = Tbl(csv(the.file))
  for c in data.y:
    vs = [r[c.at] for r in data.rows if r[c.at] != "?"]
    assert abs(c.mu - sum(vs) / len(vs)) < 1E-6
  print(len(data.rows), "rows;", len(data.x), "x;", len(data.y), "y")

def test_dist():                       # distx is a metric, in 0..1
  data = Tbl(csv(the.file))
  for _ in range(100):
    a, b, c = sample(data.rows, 3)
    ab, bc, ac = data.distx(a,b), data.distx(b,c), data.distx(a,c)
    assert data.distx(a, a) == 0 and ab == data.distx(b, a)
    assert 0 <= ab <= 1 and ac <= ab + bc + 1E-9
  print("distx: zero to self, symmetric, triangle holds")

def test_disty():                      # sorted by d2h: best first
  data = Tbl(csv(the.file))
  rows = sorted(data.rows, key=data.disty)
  assert data.disty(rows[0]) < data.disty(rows[-1])
  print("best ", rows[0]); print("worst", rows[-1])

def test_labels():                     # budget rows, all from train
  data = Tbl(csv(the.file))
  train = data.rows[::2]
  lab = labels(data, train)
  ids = set(map(id, train))
  assert len(lab.rows) == the.budget and all(id(r) in ids
                                             for r in lab.rows)
  assert len(best(lab)) == int(the.budget ** the.bexp)
  print(len(lab.rows), "labels;", len(best(lab)), "best")

def test_plan():                       # k=0: no change; else <= k changes
  data = Tbl(csv(the.file))
  train, test = data.rows[::2], data.rows[1::2]
  plan = planner(data, labels(data, train))
  for r in test[:50]:
    assert plan(r, 0) == r
    assert sum(a != b for a, b in zip(r, plan(r))) <= k4or8(data)
    assert all(r[c.at] == plan(r)[c.at] for c in data.y)
  r = max(test, key=data.disty)        # a bad row; its plan; their judge
  new, ref = plan(r), referee(data, test, r)
  show = lambda v: f"{v:.0f}" if isinstance(v, float) else str(v)
  print(f"{'':6}", *[f"{c.txt:>8}" for c in data.x])
  print(f"{'before':6}", *[f"{show(r[c.at]):>8}" for c in data.x])
  print(f"{'after':6}", *[f"{show(new[c.at]):>8}" if new[c.at] != r[c.at]
                          else f"{'.':>8}" for c in data.x])
  print(f"d2h of nearest test row: {ref(r):.2f} -> {ref(new):.2f}"
        "  (0 = best)")

def test_gain():                       # plans help; no change, no gain
  data = Tbl(csv(the.file))
  assert gain(data, 0) == 0
  g = gain(data)
  assert g > 0
  print(f"win gain {g:+.3f} with k={k4or8(data)} changes, "
        f"{the.budget} random labels")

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

if __name__ == "__main__": cli(sys.argv[1:]) if sys.argv[1:] else print(
  __doc__)
