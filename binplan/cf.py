#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
cf: helpers shared by the counterfactual planners (cf_*.py). Those
plan via a model of the labels (y via Labels only); feature ranges,
and any autoencoder, use train x. Their libraries load lazily.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
"""
from slope import *

def spec(data, rows):                  # per x col: (col, lo, hi) or cats
  out = []
  for c in data.x:
    vs = [r[c.at] for r in rows if r[c.at] != "?"]
    out.append((c, min(vs), max(vs)) if isa(c, Num) else
               (c, sorted({str(v) for v in vs}), None))
  return out

def goods(data, lab):                  # 1 if a label is best, else 0
  good = {id(r) for r in best(data, lab)}
  return [int(id(r) in good) for r in lab.rows]

def memoized(prep):                    # batch prep(rows, k) -> plan
  memo = {}                            # prep fills memo[id(row)]
  def plan(row, k):
    if id(row) not in memo: prep([row], k, memo)
    return memo[id(row)]
  plan.prep = lambda rows, k: prep(rows, k, memo)
  return plan

# Raw = whatever the method returns; "@k" keeps its k biggest changes.
# One raw planner per fold, shared by the raw and "@k" variants.
def shared(build):
  def mk(data, lab, cap=False):
    if build.__name__ not in lab: lab[build.__name__] = build(data, lab)
    raw = lab[build.__name__]
    def plan(row, k):
      new = raw(row, k)
      return toward(data, row, new, k) if cap else new
    if hasattr(raw, "prep"): plan.prep = raw.prep
    return plan
  return mk

def quiet(fn):                         # run fn; swallow its printing
  import io
  from contextlib import redirect_stdout, redirect_stderr
  with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
    return fn()
