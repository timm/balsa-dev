#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
tests: one test_x() per claim; run via ./binplan_eg.py --x, or --all.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
"""
import inspect, sys, traceback
from random import random
from rig import *
from rivals import *
from xtree import Tree
from eg_dose import sweep
from eg_maps import bootmap, onemap
from cf import spec, shared
from cf_tabicl import tabicl
from cf_revise import _revise
from cf_dice import _dice
from cf_rl import _cfrl
from cf_nsga3 import nsga3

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

def test_sub():                        # (a+b) - b == a
  a, b, ab = Num(), Num(), Num()
  for v in range(10): a.add(ab.add(v))
  for v in range(5, 20): b.add(ab.add(v))
  c = ab.sub(b)
  assert c.n == a.n and abs(c.mu - a.mu) + abs(c.sd() - a.sd()) < 1E-9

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

def test_tree():                       # every row lands in one leaf
  data = Tbl(csv(the.file))
  rows = sample(data.rows, the.budget)
  tree = Tree(data, rows, data.disty)
  tree.show()
  leaves = [l for _, l in tree.leaves()]
  assert sum(l.ys.n for l in leaves) == len(rows)
  assert all(any(tree.leaf(r) is l for l in leaves) for r in rows)

def test_same():                       # a list is the same as itself
  xs = [random() for _ in range(50)]
  assert same(xs, xs) and not same(xs, [x + 1 for x in xs])
  r = rank({"a": xs, "b": xs, "c": [x + 1 for x in xs]}, reverse=True)
  assert r == {"c": 1, "a": 2, "b": 2}, r

def test_run():                        # 5x2, every arm on the same folds
  for arm, ws in runs(Tbl(csv(the.file)), ARMS).items():
    print(arm, f"{sum(ws)/len(ws):5.1f}", *[f"{w:.0f}" for w in ws])
    assert all(w <= 100 for w in ws)   # nothing beats the best row

def test_oracle():                     # RQ0: can we trust the rig?
  data = Tbl(csv(the.file))
  train, test = next(xval(data.rows))
  a = assess(data, train, test)
  print(f"unchanged: rho(guess,true) {a.guess:.2f}  "
        f"rho(oracle,true) {a.oracle:.2f}  oracle |err| {a.err:.3f}")
  print(f"planned:   rho(guess,oracle) {a.planned:.2f}  gain guessed "
        f"{a.promised:.3f}  by oracle {a.got:.3f}  "
        f"(no change {a.null:.3f})")
  assert a.guess > 0                   # the guesser beats a coin

def test_topk():                       # k=0 is no change; k caps changes
  data = Tbl(csv(the.file))
  train, test = next(xval(data.rows))
  plan, row = topk(data, acquireBestRest(data, train)), test[0]
  assert plan(row, 0) == row
  for k in range(1, 4): assert changed(row, plan(row, k)) <= k
  print(*[f"k={k} {g:+.3f}" for k, g in
          zip(range(5), sweep(data, train, test, range(5)))])

def test_xtree():                      # plans change at most k columns
  data = Tbl(csv(the.file))
  train, test = next(xval(data.rows))
  lab = acquireBestRest(data, train)
  for planner in (topk, nbn, xtree):
    plan = planner(data, lab)
    for r in test[:20]:
      for k in (0, 1, 3): assert changed(r, plan(r, k)) <= k
  print(test[0], "->", xtree(data, lab)(test[0], k4or8(data)))

def test_noleak():                     # method code: y via Labels only
  for f in (acquireRand, acquireBestRest, nn, best, toward, topk, nbn,
            xtree, planner, mutate, alves, randk, tabicl, xk, hybrid,
            spec, _revise, _dice, _cfrl, shared, sa, nsga3, rndnudge,
            rnd, explain, static, rndstatic, bootmap, onemap, pairmap,
            picks, advise, binplan, plan, binplanner, rndbinplan,
            sidemap, sided):
    assert "disty" not in inspect.getsource(f), f.__name__
  data = Tbl(csv(the.file))
  lab, caught = clone(data, data.rows[:10], Labels), False
  try: lab.d2h(data.rows[10])
  except AssertionError: caught = True
  assert caught, "y of an unlabelled row was allowed"
  print("no leaks: methods see y only via Labels")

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
