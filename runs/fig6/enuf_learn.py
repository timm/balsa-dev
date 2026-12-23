#!/usr/bin/env python3
# "name,score,sd,secs,f1 f2 ..." -- per-fold scores, so the figures can
# draw the sd strip. cls = AUC per split (higher better); reg = MAE /
# MAE(mean) as a percent (lower better). The regression target is the
# "!" column when the table names one (Torgo), else the y goals (SE).
import os, sys, time, random, statistics as st
from enuf.data import Tbl, clone, disty, mean
from enuf.lib import csv, shuffle, xval
from enuf.classify import classify
from enuf.regress import regress
from enuf.stats import auc
import enuf.classify as CLS
import enuf.regress as REG

mode, f = sys.argv[1], sys.argv[2]
CLS.the.repeats = REG.the.repeats = 10   # 10 folds, as the old rig
t0 = time.time(); vals = []
if mode == "cls":
    tbl = Tbl(csv(f)); at = tbl.cols.klass
    if at is None: sys.exit(0)
    for train, test in xval(tbl.rows, CLS.the.repeats):
        votes = classify(tbl, train, None, CLS.the.cap, CLS.the.cuts,
                         CLS.the.voters)
        got = [(votes(r), r[at]) for r in test[:CLS.the.test] if r[at] != "?"]
        vals += [100 * mean(auc([(v.get(c, 0), k == c) for v, k in got])
                            for c in {k for _, k in got})]
else:
    random.seed(1)
    tbl = Tbl(csv(f)); tbl = clone(tbl, shuffle(tbl.rows)[:REG.the.rows])
    at  = tbl.cols.klass
    y   = (lambda r: r[at]) if at is not None else (lambda r: disty(tbl, r))
    tbl = clone(tbl, [r for r in tbl.rows if y(r) != "?"])
    for train, test in xval(tbl.rows, REG.the.repeats):
        guess = regress(tbl, y, train, REG.the.cap, REG.the.cuts,
                        REG.the.voters)
        mu = mean(map(y, train))
        vals += [100 * mean(abs(guess(r) - y(r)) for r in test)
                 / (mean(abs(mu - y(r)) for r in test) + 1e-32)]
secs = time.time() - t0
sd = st.stdev(vals) if len(vals) > 1 else 0
se = "se" if ("/se/" in f or "/optimize/" in f) else "nonse"
print(f"{os.path.basename(f)[:-4]},{se},{mean(vals):.2f},{sd:.2f},{secs:.2f},"
      + " ".join(f"{v:.2f}" for v in vals), flush=True)
