#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
notbad: planning with bins. Label a few rows; score each attribute's
bins by best/rest pairs; plan a row by moving it into the top bins.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license

usage: ./notbad.py [--key value ...] [--demo | --map]
  e.g. ./notbad.py --file data.csv --map
Options: see about.py.
"""
import sys
from bisect import bisect_left, bisect_right
from random import sample, seed
from data import *

def k4or8(data): return 4 if len(data.x) <= 11 else 8  # see notbad_knee

# Bins: per Num, equal-frequency cuts. A bin is named by its least value.
def borders(data, rows=None):          # num col.at -> (cuts, bin lows)
  out = {}
  for c in data.x:
    if isa(c, Num):
      vs = sorted(r[c.at] for r in rows or data.rows if r[c.at] != "?")
      step = max(1, len(vs) // the.bins)
      cuts = sorted(set(vs[step::step][:the.bins - 1]))
      lows = [vs[0]] + [vs[bisect_right(vs, x)] for x in cuts
                        if bisect_right(vs, x) < len(vs)]
      out[c.at] = (cuts, lows)
  return out

def binof(c, v, cuts):                 # sym: itself; num: its bin's low
  if v == "?" or not isa(c, Num): return v
  cut, lows = cuts[c.at]
  return lows[min(len(lows) - 1, bisect_left(cut, v))]

def bestRest(lab):                     # labels sorted: top sqrt(n), others
  rows = sorted(lab.rows, key=lab.d2h)
  n = max(2, int(len(rows) ** .5))
  return rows[:n], rows[n:]

# Scores: every (best, rest) pair adds w = d2h(rest) - d2h(best) to the
# best row's bins and -w to the rest row's; then all / sum w. Summed
# over its pairs, a best row b weighs |rest| * (mean(rest) - d2h(b)) and
# a rest row r weighs -|best| * (d2h(r) - mean(best)): one pass, no pairs.
def pairmap(data, lab, cuts):          # col.at -> {bin: -1..1}
  best, rest = bestRest(lab)
  mu = lambda rows: sum(map(lab.d2h, rows)) / len(rows)
  mb, mr = mu(best), mu(rest)
  ws = [(b, len(rest) * (mr - lab.d2h(b))) for b in best] + \
       [(r, -len(best) * (lab.d2h(r) - mb)) for r in rest]
  tw = len(best) * len(rest) * (mr - mb) or 1   # all ties: no picks
  d = {c.at: {} for c in data.x}
  for row, w in ws:
    for c in data.x:
      v = binof(c, row[c.at], cuts)
      if v != "?": d[c.at][v] = d[c.at].get(v, 0) + w
  return {at: {v: x / tw for v, x in bs.items()} for at, bs in d.items()}

# List: the best scoring bin of each attribute (bins of one attribute
# are slices of one line, so the best says what the attribute wants);
# best first; the top n (default 4 or 8). One rule per attribute, so
# n rules are n attributes.
def picks(data, d, n=None):            # -> [(col.at, bin, score)]
  tmp = [max(((x,at,v) for v, x in bs.items() if x > 0), default=None)
         for at, bs in d.items()]
  return [(at, v, x) for x, at, v in
          sorted((t for t in tmp if t), reverse=True)[:n or k4or8(data)]]

# Plan: for the first j picks, a row outside the bin moves to its low.
# One rule per attribute (see picks), so j rules change at most j of
# them, and a row already inside a rule's bin is left alone.
def advise(data, row, ps, j, cuts):
  new = row[:]
  for at, v, _ in ps[:j]:
    if binof(data.cols[at], new[at], cuts) != v: new[at] = v
  return new

def notbad(data, lab, n=None):        # labels -> the list and its bins
  cuts = borders(data, lab.rows)       # cuts from the labels only
  d = pairmap(data, lab, cuts)
  return Box(cuts=cuts, scores=d, picks=picks(data, d, n))

def plan(data, bp, row, k): return advise(data, row, bp.picks, k, bp.cuts)

# demo ------------------------------------------------------------------
def span(bp, at, v):                   # a bin as text, by its edges:
  if at not in bp.cuts: return str(v)  # "..108", "108..140", "304+", "n"
  cut, lows = bp.cuts[at]; j = lows.index(v)
  lo = say(cut[j - 1]) if j else ""
  return f"{lo}..{say(cut[j])}" if j < len(cut) else f"{lo}+"

# The map, as text. Picked columns, best first. want: bins that score
# above zero, best first; avoid: those below, worst first. One bin per
# line; scores run -100..100.
def report(data, bp):
  ats, rows = [], [["attribute", "want", "score", "avoid", "score"], None]
  for at, _, _ in bp.picks:
    if at not in ats: ats.append(at)
  for at in ats:
    d = {v: round(100 * x) for v, x in bp.scores[at].items()}
    cell = lambda vs, j: ([span(bp, at, vs[j]), str(d[vs[j]])]
                          if j < len(vs) else ["", ""])
    want = sorted((v for v in d if d[v] > 0), key=lambda v: -d[v])
    avoid = sorted((v for v in d if d[v] < 0), key=lambda v: d[v])
    for j in range(max(len(want), len(avoid))):
      rows += [["" if j else data.cols[at].txt] + cell(want, j)
               + cell(avoid, j)]
    rows += [None]                     # None = a rule
  w = [max(len(r[c]) for r in rows if r) for c in range(5)]
  for r in rows[:-1]:
    if r: yield (f"{r[0]:<{w[0]}} | {r[1]:<{w[1]}}  {r[2]:>{w[2]}} | "
                 f"{r[3]:<{w[3]}}  {r[4]:>{w[4]}}")
    else: yield "-+-".join("-" * n for n in (w[0], w[1] + 2 + w[2],
                                             w[3] + 2 + w[4]))

def setup():                           # one split; the list from 45 labels
  seed(the.seed); data = Tbl(csv(the.file))
  rows = sample(data.rows, len(data.rows))
  train, test = rows[::2], rows[1::2]
  k = the.k or k4or8(data)
  bp = notbad(data, clone(data, sample(train, the.labels), Labels), k)
  return data, test, k, bp

def eg_map():                          # just the map
  data, _, _, bp = setup()
  for s in report(data, bp): print(s)

def eg_demo():                         # the list, the map, before/after
  data, test, k, bp = setup()
  print(f"{the.file}: {len(data.rows)} rows, {len(data.x)} x, k={k}")
  print("\nplan:")
  for at, v, x in bp.picks:
    print(f"  {round(100 * x):4}  {data.cols[at].txt} {span(bp, at, v)}")
  print(); print(*report(data, bp), sep="\n")
  win = lambda r: data.win(data.disty(data.nearest(test, r)))  # referee
  mu = lambda f: sum(map(f, test)) / len(test)
  print(f"\nmean win of {len(test)} test rows: before {mu(win):.2f}, after "
        f"{mu(lambda r: win(plan(data, bp, r, k))):.2f}"
        "  (0 = average row, 1 = best)")

if __name__ == "__main__":             # no --demo or --map: run the demo
  cli(sys.argv[1:], dict(demo=eg_demo, map=eg_map)) or eg_demo()
