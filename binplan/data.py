#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
data: columns (Num, Sym), tables (Tbl) and labels (Labels) for csv
files whose first row names the columns. Options: see about.py.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
"""
import re
import about
from math import exp, inf, log
from os.path import expanduser

class Box(dict):                       # a dict, with dot access too
  __getattr__, __setattr__ = dict.get, dict.__setitem__
  def __repr__(i): return type(i).__name__ + say(dict(i))

def of(doc):                           # @of("..") def f(i:Num): f -> Num.f
  def deco(fn):
    fn.__doc__ = doc
    setattr(fn.__annotations__[fn.__code__.co_varnames[0]], fn.__name__, fn)
    return fn
  return deco

# columns ---------------------------------------------------------------
# Upper = Num, else Sym. Ends: + - goal, ! class, X skip. ? = unknown.
class Num(Box):
  def __init__(i, txt=" ", at=0):
    i.at, i.txt, i.n, i.mu, i.m2, i.lo, i.hi = at,txt,0,0,0,inf,-inf
    i.goal = txt[-1] != "-"              # heaven: 1 for "+", 0 for "-"
  def add(i, v):
    if v != "?":
      i.n += 1; d = v - i.mu; i.mu += d / i.n; i.m2 += d * (v - i.mu)
      i.lo, i.hi = min(v, i.lo), max(v, i.hi)
    return v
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

class Sym(Box):
  def __init__(i, txt=" ", at=0): i.at, i.txt, i.n, i.has = at,txt,0,{}
  def add(i, v):
    if v != "?": i.n += 1; i.has[v] = 1 + i.has.get(v, 0)
    return v
  def mid(i): return max(i.has, key=i.has.get) if i.has else "?"
  def div(i):                          # entropy
    return -sum(c/i.n * log(c/i.n, 2) for c in i.has.values() if c>0)
  def norm(i, v): return v
  def distx(i, a, b): return 1 if a == b == "?" else a != b

# tables ----------------------------------------------------------------
class Tbl(Box):
  def __init__(i, rows):
    rows = iter(rows)
    i.cols = [(Num if s[0].isupper() else Sym)(s, at)
              for at, s in enumerate(next(rows))]
    i.x = [c for c in i.cols if c.txt[-1] not in "+-!X"]
    i.y = [c for c in i.cols if c.txt[-1] in "+-"]
    i.rows = []
    for row in rows: i.add(row)
  def add(i, row):
    for c in i.cols: c.add(row[c.at])
    i.rows.append(row); return row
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

def clone(data, rows=[], what=Tbl):    # same columns, new rows
  return what([[c.txt for c in data.cols]] + rows)

def mids(data, rows): return [c.mid() for c in clone(data, rows).cols]

# labels ----------------------------------------------------------------
# RULE: method code sees y only through Labels: built from labelled rows,
# y scaled by them alone; asking an unlabelled row's y is an error.
# Make one with clone(data, rows, Labels).
# Evaluators (referee, scores) may use data.disty: they see all y.
class Labels(Tbl):                     # a Tbl of the labelled rows only
  def add(i, row):
    i.ids = i.ids or set()
    i.ids.add(id(row)); return super().add(row)
  def d2h(i, row):                     # distance to heaven; 0 = best
    assert id(row) in i.ids, "y of an unlabelled row"
    return i.disty(row)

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

def cli(args, fns={}):                 # --key value sets the.key; --name
  n = 0                                # runs fns[name]. Returns #fns run.
  while args:
    k = args.pop(0).lstrip("-")
    if k in fns: n += 1; fns[k]()
    elif k in the: the[k] = thing(args.pop(0))
    else: print(f"?? unknown: {k}")
  return n

# One `the` for every file: the "key=value" pairs of about.py's help.
the = Box(**{k: thing(v)
             for k, v in re.findall(r"(\w+)=(\S+)", about.__doc__)})

if __name__ == "__main__": print(about.__doc__)
