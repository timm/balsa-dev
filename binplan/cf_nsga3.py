#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
cf_nsga3: NSGA-III (pymoo). Scores mutants by the goals of their
nearest label, one objective per goal. <= k changes (a repair),
~1000 evaluations. Needs numpy, pymoo.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
"""
from cf import *

def nsga3(data, lab, pop=52, gens=20):
  import numpy as np
  from pymoo.algorithms.moo.nsga3 import NSGA3
  from pymoo.core.problem import Problem
  from pymoo.core.repair import Repair
  from pymoo.optimize import minimize
  from pymoo.util.ref_dirs import get_reference_directions
  sp = spec(data, lab.train)
  isn = np.array([b is not None for c, a, b in sp])
  def code(c, a, b, v):                # cell -> number; ? -> nan
    if v == "?": return np.nan
    if b is not None: return c.norm(v)
    return float(a.index(str(v))) if str(v) in a else -1.0
  L = np.array([[code(c, a, b, r[c.at]) for c, a, b in sp]
                for r in lab.rows])
  Y = np.array([[(c.mid() if r[c.at] == "?" else r[c.at]) *
                 (-1 if c.goal else 1) for c in data.y] for r in lab.rows])
  ys = np.array([lab.d2h(r) for r in lab.rows])
  def near(M):                         # slope's distx, vectorised: 1nn
    a, b = M[:, None, :], L[None, :, :]
    na, nb = np.isnan(a), np.isnan(b)
    a2 = np.where(na, (b < .5).astype(float), a)
    b2 = np.where(nb, (a2 < .5).astype(float), b)
    d = np.where(isn, np.abs(a2 - b2), (a != b).astype(float))
    d = np.where(na & nb, 1.0, d)
    return np.argmin((d ** the.p).sum(2), axis=1)
  lo = np.array([a if b is not None else 0 for c, a, b in sp], float)
  hi = np.array([b if b is not None else len(a) - 1E-6
                 for c, a, b in sp], float)
  m = len(data.y)
  dirs = (np.array([[1.0]]) if m == 1 else
          get_reference_directions("energy", m, pop, seed=the.seed))
  def cells(X):                        # decision vector -> coded cells
    C = np.empty_like(X)
    for j, (c, a, b) in enumerate(sp):
      C[:, j] = ([c.norm(v) for v in X[:, j]] if b is not None
                 else np.floor(X[:, j]))
    return C
  def plan(row, k):
    x0 = np.array([(c.mid() if row[c.at] == "?" else row[c.at])
                   if b is not None else
                   (a.index(str(row[c.at])) + .5
                    if str(row[c.at]) in a else 0.5)
                   for c, a, b in sp], float)
    c0 = cells(x0[None, :])[0]
    keep = np.array([row[c.at] == "?" for c, a, b in sp])
    coded = lambda X: np.where(keep & (X == x0), np.nan, cells(X))
    class Cap(Repair):                 # keep the k biggest changes
      def _do(self, problem, X, **kw):
        C = cells(X)
        gap = np.where(isn, np.abs(C - c0), (C != c0).astype(float))
        for i in range(len(X)):
          off = np.argsort(-gap[i])[k:]
          X[i, off] = x0[off]
        return X
    class P(Problem):
      def _evaluate(self, X, out, *a, **kw): out["F"] = Y[near(coded(X))]
    res = minimize(P(n_var=len(sp), n_obj=m, xl=lo, xu=hi),
                   NSGA3(ref_dirs=dirs, pop_size=pop, repair=Cap()),
                   ("n_gen", gens), seed=the.seed, verbose=False)
    X = res.pop.get("X")
    C = coded(X)
    j = min(range(len(X)), key=lambda i: (ys[near(C[i:i+1])[0]],
                                          (X[i] != x0).sum()))
    new = row[:]
    for t, (c, a, b) in enumerate(sp):
      if X[j, t] != x0[t]:
        new[c.at] = X[j, t] if b is not None else thing(a[int(X[j, t])])
    return new
  plan.near, plan.code, plan.sp = near, code, sp   # for tests
  return plan
