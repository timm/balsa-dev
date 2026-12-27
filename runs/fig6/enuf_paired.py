#!/usr/bin/env python3
# enuf on the EXACT folds lgbm and TabICL used: runs/*.dat lists each
# fold's test row numbers, so every learner now sees the same splits
# and the comparison is paired. "name,se,mean,sd,secs,f1 f2 ..."
import os, sys, time, statistics as st
from enuf.data import Tbl, clone, disty, mean
from enuf.lib import csv
from enuf.classify import classify
from enuf.regress import regress
from enuf.stats import auc
import enuf.classify as CLS
import enuf.regress as REG

mode, path, folds = sys.argv[1], sys.argv[2], sys.argv[3]
name = os.path.basename(path)[:-4]
tbl  = Tbl(csv(path))
rows = tbl.rows                      # csv order: what the .dat indexes
vals, t0 = [], time.time()
for ln in open(folds):               # one line per fold of this set
  test = [rows[i] for i in map(int, ln.split("|")[-1].split()) if i < len(rows)]
  if not test: continue
  seen  = {id(r) for r in test}
  train = [r for r in rows if id(r) not in seen]
  if mode == "cls":
    at = tbl.cols.klass
    votes = classify(tbl, train, None, CLS.the.cap, CLS.the.cuts,
                     CLS.the.voters)
    got = [(votes(r), r[at]) for r in test[:CLS.the.test] if r[at] != "?"]
    if not got: continue
    vals += [100 * mean(auc([(v.get(c, 0), k == c) for v, k in got])
                        for c in {k for _, k in got})]
  else:
    at = tbl.cols.klass
    y  = (lambda r: r[at]) if at is not None else (lambda r: disty(tbl, r))
    tr = [r for r in train if y(r) != "?"]; te = [r for r in test if y(r) != "?"]
    if not tr or not te: continue
    guess = regress(tbl, y, tr, REG.the.cap, REG.the.cuts, REG.the.voters)
    mu = mean(map(y, tr))
    vals += [100 - 100 * mean(abs(guess(r) - y(r)) for r in te)
             / (mean(abs(mu - y(r)) for r in te) + 1e-32)]
if vals:
  se = "se" if ("/se/" in path or "/optimize/" in path) else "nonse"
  print(f"{name},{se},{mean(vals):.2f},"
        f"{st.stdev(vals) if len(vals) > 1 else 0:.2f},"
        f"{time.time() - t0:.2f}," + " ".join(f"{v:.2f}" for v in vals),
        flush=True)
