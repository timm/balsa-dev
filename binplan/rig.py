#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
rig: how planners are graded. Data sets, folds, the shoot-out, the
one-line report, and running one flag over all 62 sets at once.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
"""
import os, sys
from time import perf_counter as time
from random import sample, seed
from slope import *

HERE  = os.path.dirname(os.path.abspath(__file__))
MOOT  = "~/gits/moot/optimize"

# data sets -------------------------------------------------------------
def sets():                            # the 62 data sets' names
  return [l.strip() for l in open(HERE + "/../runs/active-sets.txt")
          if l.strip()]

def load(name): return Tbl(csv(f"{MOOT}/{name}.csv"))

def each():                            # (name, data) for the 62 sets
  for name in sets(): yield name, load(name)

def setname():                         # .../misc/auto93.csv -> misc/auto93
  return "/".join(the.file.split("/")[-2:])[:-4]

def folds(data, reps=5):               # (f, train, test), seeded per fold
  for f, (train, test) in enumerate(xval(data.rows, reps)):
    seed(the.seed + f)
    yield f, train, test

# checks on the rig itself ---------------------------------------------
ARMS = {"acquire": (acquireBestRest, nn), "random ": (acquireRand, nn)}

def runs(data, arms):                  # arm -> one score per fold
  out = {arm: [] for arm in arms}
  for f, (train, test) in enumerate(xval(data.rows)):
    for arm, (trainer, tester) in arms.items():
      seed(the.seed + f)               # same pool for every arm
      out[arm] += [optimize(data, train, test, trainer, tester)]
  return out

# RQ0 on one fold: rank agreement (rho) and mean gains, on 50 test rows.
def assess(data, train, test, n=50):
  lab, y = acquireBestRest(data, train), data.disty
  guess, plan = nn(data, lab), planner(data, lab)
  rs = sample(test, min(n, len(test)))
  y0, y1 = [y(r) for r in rs], [guess(r) for r in rs]
  y2 = [oracle(data, test, r, r) for r in rs]     # no change
  news = [plan(r) for r in rs]
  p1 = [guess(x) for x in news]
  p2 = [oracle(data, test, r, x) for r, x in zip(rs, news)]
  gap = lambda xs, ys: sum(a - b for a, b in zip(xs, ys)) / len(rs)
  return Box(guess=spearman(y1, y0), oracle=spearman(y2, y0),
             err=sum(abs(a - b) for a, b in zip(y2, y0)) / len(rs),
             planned=spearman(p1, p2), promised=gap(y1, p1),
             got=gap(y0, p2), null=gap(y0, y2))

# report: one line per set, "planner:gain:changes:far:secs" ------------
def show(name, data, res, *extra):
  print(name, len(data.x), *extra, *[f"{p}:{g:.4f}:{k:.2f}:{d:.4f}:{t:.3f}"
        for p, (g, k, d, t) in res.items()], flush=True)

# shoot-out -------------------------------------------------------------
# Per fold, every planner gets the same labels, the same n random test
# rows and the same referee. Per planner: mean win gain, attributes
# changed, plan's distance to its nearest real test row (plausibility),
# and seconds. labels=0: acquire; else that many random labels.
def shootout(data, planners, n=100, labels=0):
  out = {p: [0, 0, 0, 0, 0] for p in planners}  # gain,changes,far,n,secs
  for f, train, test in folds(data):
    lab = (clone(data, sample(train, min(labels, len(train))), Labels)
           if labels else acquireBestRest(data, train))
    lab.train = train                  # x only: VAE, DiCE feature ranges
    plans = {}
    for p, (mk, kf) in planners.items():
      t = time(); plans[p] = (mk(data, lab), kf(data))
      out[p][4] += time() - t
    if labels: seed(the.seed + f + 10**6)   # same test rows in any run
    rs = sample(test, min(n, len(test)))
    for p, (plan, k) in plans.items():
      t = time()
      if hasattr(plan, "prep"): plan.prep(rs, k)   # batch planners
      out[p][4] += time() - t
    for r in rs:
      near = [t for t in sample(test, min(the.near, len(test)))
              if t is not r]
      y0 = data.disty(data.nearest(near, r))
      for p, (plan, k) in plans.items():
        t = time(); new = plan(r, k); out[p][4] += time() - t
        nb = data.nearest(near, new)
        o = out[p]
        o[0] += data.win(data.disty(nb)) - data.win(y0)
        o[1] += sum(a != b for a, b in zip(r, new))
        o[2] += data.distx(new, nb); o[3] += 1
  return {p: [o[0]/o[3], o[1]/o[3], o[2]/o[3], o[4]]
          for p, o in out.items()}

def line(planners, **kw):              # shoot-out on the.file, 1 line
  data = Tbl(csv(the.file))
  show(setname(), data, shootout(data, planners, **kw))

def all62(planners):                   # shoot-out on 62 sets, in turn
  for name, data in each(): show(name, data, shootout(data, planners))

# 62 sets, jobs at once: run "binplan_eg.py --file set flag" per set,
# print the last line of each.
def par(flag, jobs=4, extra=[], cap=1800):
  import subprocess
  from concurrent.futures import ThreadPoolExecutor
  env = dict(os.environ, OMP_NUM_THREADS="2", TQDM_DISABLE="1")
  def one(name):
    cmd = [sys.executable, "-B", HERE + "/binplan_eg.py", "--file",
           f"{MOOT}/{name}.csv", *extra, flag]
    try:
      out = subprocess.run(cmd, capture_output=True, text=True, env=env,
                           timeout=cap).stdout.strip()
      print("done", name, file=sys.stderr, flush=True)   # progress
      return out.splitlines()[-1] if out else f"{name} error"
    except subprocess.TimeoutExpired: return f"{name} timeout"
  with ThreadPoolExecutor(jobs) as pool:
    for out in pool.map(one, sets()): print(out, flush=True)
