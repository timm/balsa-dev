#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
binplan: planning with bins. Label a few rows; score each attribute's
bins by best/rest pairs; plan a row by moving it into the top bins.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license

usage: ./binplan.py [--key value ...]   e.g. --file data.csv --k 4

Options:
  seed=1234567891   random number seed
  budget=45         labels to buy
  bins=5            bins per numeric column (equal frequency)
  pairs=100         best/rest pairs sampled to score the bins
  k=0               items of the list to apply (0 = 4 or 8, by #x)
  file=~/gits/moot/optimize/misc/auto93.csv
"""
import re, sys
from bisect import bisect_left, bisect_right
from math import sqrt
from random import choice, sample, seed
from os.path import expanduser

class Box(dict):                       # a dict, with dot access too
  __getattr__, __setattr__ = dict.get, dict.__setitem__

def thing(s):                          # "2" -> 2, "2.5" -> 2.5, else str
  for f in (int, float):
    try: return f(s)
    except ValueError: pass
  return s.strip()

def csv(file):                         # rows of things
  with open(expanduser(file)) as f:
    for s in f:
      if s := s.strip(): yield [thing(x) for x in s.split(",")]

# data ------------------------------------------------------------------
# Header: Upper = number, else symbol. Ends: + - goals, X skip.
def Data(rows):
  rows = iter(rows); names = next(rows)
  i = Box(names=names, rows=list(rows))
  i.x = [c for c, s in enumerate(names) if s[-1] not in "+-X"]
  i.y = [(c, s[-1] == "+") for c, s in enumerate(names) if s[-1] in "+-"]
  i.num = {c for c, s in enumerate(names) if s[0].isupper()}
  return i

def d2h(data, rows):                   # row -> distance to heaven, 0..1,
  ok = lambda c: [r[c] for r in rows if r[c] != "?"]
  lo = {c: min(ok(c)) for c, _ in data.y}   # y scaled by these rows only
  hi = {c: max(ok(c)) for c, _ in data.y}
  def f(r):
    ds = [((r[c] - lo[c]) / (hi[c] - lo[c] + 1E-32) - up) ** 2
          for c, up in data.y if r[c] != "?"]
    return sqrt(sum(ds) / max(1, len(ds)))
  return f

# binplan ---------------------------------------------------------------
def cuts(data, rows):                  # num col -> (cuts, bin lows)
  out = {}
  for c in data.x:
    if c in data.num:
      vs = sorted(r[c] for r in rows if r[c] != "?")
      step = max(1, len(vs) // the.bins)
      cut = sorted(set(vs[step::step][:the.bins - 1]))
      lows = [vs[0]] + [vs[bisect_right(vs, x)] for x in cut
                        if bisect_right(vs, x) < len(vs)]
      out[c] = (cut, lows)
  return out

def bin(cut, c, v):                    # sym: itself; num: bin's least value
  if v == "?" or c not in cut: return v
  edges, lows = cut[c]
  return lows[min(len(lows) - 1, bisect_left(edges, v))]

def binplan(data, lab):                # labelled rows -> plan(row, k)
  y = d2h(data, lab)
  lab = sorted(lab, key=y)
  n = int(sqrt(len(lab)))
  best, rest = lab[:n], lab[n:]
  cut, W, tw = cuts(data, lab), {}, 1E-32
  for _ in range(the.pairs):           # better row's bins up, worse's down
    b, r = choice(best), choice(rest)
    w = y(r) - y(b); tw += w
    for c in data.x:
      for v, s in ((bin(cut, c, b[c]), w), (bin(cut, c, r[c]), -w)):
        if v != "?": W[c, v] = W.get((c, v), 0) + s
  rules = sorted(((x / tw, c, v) for (c, v), x in W.items() if x > 0),
                 reverse=True)
  def plan(row, k):                    # move row into the first k bins
    new, done = row[:], {}
    for _, c, v in rules[:k]:
      done.setdefault(c, set()).add(v)
      if bin(cut, c, new[c]) not in done[c]: new[c] = v
    return new
  plan.rules, plan.cut = rules, cut
  return plan

# demo ------------------------------------------------------------------
def demo():                            # one split: list, then before/after
  data = Data(csv(the.file)); seed(the.seed)
  rows = sample(data.rows, len(data.rows))
  train, test = rows[: len(rows) // 2], rows[len(rows) // 2:]
  k = the.k or (4 if len(data.x) <= 11 else 8)
  plan = binplan(data, sample(train, the.budget))
  print(f"{the.file}: {len(data.rows)} rows, {len(data.x)} x, k={k}\n")
  for x, c, v in plan.rules[:k]:        # numbers: [least, top] of the bin
    if c in data.num:
      edges, lows = plan.cut[c]; j = lows.index(v)
      say = f"in [{v}, {edges[j]}]" if j < len(edges) else f">= {v}"
    else: say = f"== {v}"
    print(f"  {x:+.2f}  {data.names[c]} {say}")
  y = d2h(data, data.rows)             # grading only: all y, all rows
  ys = [y(r) for r in data.rows]
  mu, lo = sum(ys) / len(ys), min(ys)
  win = lambda r: (mu - y(r)) / (mu - lo + 1E-32)  # 0 average, 1 best
  rng = {c: (min(v), max(v)) for c in data.num if c in data.x
         for v in [[r[c] for r in data.rows if r[c] != "?"]]}
  def gap(c, a, b):                    # 0..1; num: share of range
    if "?" in (a, b): return 1
    if c not in rng: return a != b
    return abs(a - b) / (rng[c][1] - rng[c][0] + 1E-32)
  def near(r):                         # referee: nearest real test row
    return min(test, key=lambda t: sum(gap(c, t[c], r[c]) for c in data.x))
  b = sum(win(near(r)) for r in test) / len(test)
  a = sum(win(near(plan(r, k))) for r in test) / len(test)
  print(f"\nmean win of {len(test)} test rows: before {b:.2f}, after {a:.2f}"
        "  (0 = average row, 1 = best)")

the = Box(**{k: thing(v) for k, v in re.findall(r"(\w+)=(\S+)", __doc__)})

if __name__ == "__main__":
  for flag, v in zip(sys.argv[1::2], sys.argv[2::2]):
    the[flag.lstrip("-")] = thing(v)
  demo()
