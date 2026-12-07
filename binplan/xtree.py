#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
xtree: XTREE-lite. A regression tree on the labels; plan a row by
jumping to the better leaf whose cuts it breaks least. Options: about.py.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
"""
from data import *

# column extras: what the tree needs (methods() attaches them) ---------
def sub4Num(i, o):                     # i minus o (o's values were in i)
  u = Num(i.txt, i.at); u.n, u.lo, u.hi = i.n - o.n, i.lo, i.hi
  if u.n > 0:
    u.mu = (i.n * i.mu - o.n * o.mu) / u.n
    u.m2 = max(0, i.m2 - o.m2 - o.n * u.n / i.n * (o.mu - u.mu) ** 2)
  return u

def cuts4Num(i, rows, y):              # (score, col, v); x <= v goes left
  ys, left = Num(), Num()
  xy = sorted((r[i.at], ys.add(y(r))) for r in rows if r[i.at] != "?")
  for j, (x, v) in enumerate(xy[:-1]):
    left.add(v)
    if x != xy[j + 1][0] and min(left.n, ys.n - left.n) >= the.leaf:
      right = ys.sub(left)
      yield left.n * left.sd() + right.n * right.sd(), i, x

def cuts4Sym(i, rows, y):              # (score, col, v); x == v goes left
  ys, has = Num(), {}
  for r in rows:
    if (v := r[i.at]) != "?":
      has[v] = has.get(v) or Num()
      has[v].add(ys.add(y(r)))
  for v, left in has.items():
    if min(left.n, ys.n - left.n) >= the.leaf:
      right = ys.sub(left)
      yield left.n * left.sd() + right.n * right.sd(), i, v

methods(globals())                     # sub4Num -> Num.sub, ...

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

# planner ---------------------------------------------------------------
# Jump to the better leaf (lower mean d2h) whose cuts the row breaks
# least; give the first k broken columns that leaf's mid values.
def xtree(data, lab):
  tree = Tree(data, lab.rows, lab.d2h)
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
