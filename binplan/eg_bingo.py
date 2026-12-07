#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
eg_bingo: BINGO (Ganguly & Menzies). Divide rows by d FastMap
dimensions x b equal-width bins; count cells holding >= 2d rows.
BINGO = more dimensions or bins does not mean more such cells.
x only: no labels.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
"""
from random import choice
from rig import *

def corners(data, rows, d):            # d+1 far-apart rows
  some = sample(rows, min(64, len(rows)))
  ps = [choice(some)]
  while len(ps) <= d:
    far = sorted(some, key=lambda r: sum(data.distx(r, p) for p in ps))
    ps.append(far[int(.9 * (len(far) - 1))])
  return ps

def projector(data, ps):               # row -> 0..1 on each corner pair
  cs = [data.distx(a, b) or 1E-32 for a, b in zip(ps, ps[1:])]
  def project(r):
    ds = [data.distx(r, p) for p in ps]
    return [(ds[j]**2 + c*c - ds[j+1]**2) / (2*c*c)
            for j, c in enumerate(cs)]
  return project

def cells(xs, d, b):                   # cells of >= 2d rows; rows in them
  seen = {}
  for x in xs:
    k = tuple(max(0, min(b - 1, int(v * b))) for v in x[:d])
    seen[k] = seen.get(k, 0) + 1
  big = [n for n in seen.values() if n >= 2 * d]
  return len(big), sum(big) / len(xs), len(seen)

def shuffled(data):                    # each x column permuted on its own
  rows = [r[:] for r in data.rows]
  for c in data.x:
    vs = sample([r[c.at] for r in rows], len(rows))
    for r, v in zip(rows, vs): r[c.at] = v
  return clone(data, rows)

def eg_bingo(reps=5):                  # 62 sets: real vs shuffled columns
  for name, real in each():
    for kind, data in (("real", real), ("shuf", shuffled(real))):
      for rep in range(reps):
        seed(the.seed + rep)
        project = projector(data, corners(data, data.rows, 8))
        xs = [project(r) for r in data.rows]
        print(name, kind, rep, len(xs), len(data.x), *[
          "%s:%s:%s:%.3f:%s" % (d, b, *cells(xs, d, b))
          for d in range(3, 9) for b in range(3, 11)], flush=True)
