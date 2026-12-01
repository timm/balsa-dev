#!/usr/bin/env python3 -B
"""lgbm: LightGBM on balsa's cached folds, one line per fold.
usage: python3 -B rivals/lgbm.py set.csv cache/set.ids > out/lgbm/set.txt
Secs = fit + predict CPU, plus this fold's share of reading and
encoding the csv (as balsa_eg.lua --run counts). One thread."""
import os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import folds as F
import numpy as np, lightgbm as lgb
warnings.filterwarnings("ignore")

def matrix(head, data, k):
  "x matrix (nums float, syms category codes), and the category cols"
  xs = [i for i, h in enumerate(head)
        if i != k and h[-1] not in "X+-!"]
  def col(i):
    vs = [r[i] for r in data]
    if head[i][0].isupper():
      return [np.nan if v == "?" else float(v) for v in vs]
    codes = {v: j for j, v in enumerate(sorted(set(vs) - {"?"}))}
    return [codes.get(v, np.nan) for v in vs]
  cats = [j for j, i in enumerate(xs) if not head[i][0].isupper()]
  return np.array([col(i) for i in xs]).T, cats

def main(csv, cache):
  t0 = F.clock()
  head, data, n, all = F.splits(csv, cache)
  k, task = F.goal(head)
  X, cats = matrix(head, data, k)
  y = [r[k] for r in data]
  if task == "reg": y = [v if v == "?" else float(v) for v in y]
  ok = [i for i in range(len(y)) if y[i] != "?"]
  share, name = (F.clock() - t0) / len(all), F.setname(csv)
  for j, train, test in all:
    okset = set(ok)
    train = [i for i in train if i in okset]
    test  = [i for i in test if i in okset]
    t1 = F.clock()
    if task == "cls":
      m = lgb.LGBMClassifier(verbose=-1, n_jobs=1)
      m.fit(X[train], [y[i] for i in train], categorical_feature=cats)
      v = F.aucs([(y[i], dict(zip(m.classes_, p)))
                  for i, p in zip(test, m.predict_proba(X[test]))])
    else:
      m = lgb.LGBMRegressor(verbose=-1, n_jobs=1)
      m.fit(X[train], [y[i] for i in train], categorical_feature=cats)
      v = F.mae([y[i] for i in test], m.predict(X[test]))
    F.report("lgbm", task, name, j, n, "auc" if task == "cls" else "mae",
             v, F.clock() - t1 + share)

if __name__ == "__main__": main(*sys.argv[1:3])
