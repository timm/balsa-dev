#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
eg_dose: does more advice help more? Gain as the number of changes
(or picks, or rules) applied grows; and mean win before and after.
Gain = referee(old) - referee(new), same neighbours both times: zero
changes scores exactly 0, and regression to the mean cancels out.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
"""
import json
from rig import *
from rivals import *

def room(data):                        # mean d2h - best d2h
  ys = [data.disty(r) for r in data.rows]
  return sum(ys) / len(ys) - min(ys)

def worse(data, test):                 # the worse half of test
  return sorted(test, key=data.disty)[len(test) // 2:]

# RQ2 on one fold: mean gain of top-k plans, for each k, on rows from
# the worse half of test (the evaluator picks).
def sweep(data, train, test, ks, n=50):
  plan = topk(data, acquireBestRest(data, train))
  w = worse(data, test)
  rs, out = sample(w, min(n, len(w))), [0] * len(ks)
  for r in rs:
    ref = referee(data, test, r)
    for i, k in enumerate(ks):
      out[i] += (ref(r) - ref(plan(r, k))) / len(rs)
  return out

def eg_dosep(reps=5, n=100):           # one set: gain from top j picks
  data = Tbl(csv(the.file)); cuts, r0 = borders(data), room(data)
  k, out = k4or8(data), []
  for f, train, test in folds(data, 5 * reps):
    ps = picks(data, pairmap(data, acquireRand(data, train), cuts))
    g, rs = [0] * (k + 1), sample(test, min(n, len(test)))
    for r in rs:
      ref = referee(data, test, r)
      for j in range(k + 1):
        g[j] += (ref(r) - ref(advise(data, r, ps, j, cuts))) / r0 / len(rs)
    out.append(dict(g=g, n=len(ps)))
  print(json.dumps(dict(set=setname(), folds=out)), flush=True)

def eg_doseline():                     # one set: rnd:binplan, all test rows
  data = Tbl(csv(the.file)); K = 8     # gain by picks applied, by changes
  g, n, g2, n2 = [0] * (K + 1), [0] * (K + 1), {}, {}
  for f, train, test in folds(data):
    lab = acquireRand(data, train); lab.train = train
    plan = rndbinplan(data, lab)
    for r in test:
      near = [t for t in sample(test, min(the.near, len(test)))
              if t is not r]
      w0 = data.win(data.disty(data.nearest(near, r)))
      for j in range(K + 1):
        new = plan(r, min(j, k4or8(data)))
        x = data.win(data.disty(data.nearest(near, new))) - w0
        c = changed(r, new)
        g[j] += x; n[j] += 1
        g2[c] = g2.get(c, 0) + x; n2[c] = n2.get(c, 0) + 1
  print(json.dumps(dict(set=setname(), k=k4or8(data),
    dose=[a / b for a, b in zip(g, n)],
    changes={c: [g2[c] / n2[c], n2[c]] for c in sorted(g2)})), flush=True)

KS = list(range(11)) + [12, 15, 20, 25, 30, 40]

def eg_kneepline(n=50):                # one set: rnd:binplan, j picks,
  data = Tbl(csv(the.file)); g = [0] * len(KS)   # worse half of test
  fs = list(xval(data.rows))           # (all folds drawn up front)
  for f, (train, test) in enumerate(fs):
    seed(the.seed + f)
    plan = binplanner(data, acquireRand(data, train), max(KS))
    w = worse(data, test)
    rs = sample(w, min(n, len(w)))
    for r in rs:
      ref = referee(data, test, r)
      for i, k in enumerate(KS):
        g[i] += (data.win(ref(plan(r, k))) - data.win(ref(r))) \
                / len(rs) / len(fs)
  print(setname(), len(data.x), *["%.4f" % x for x in g], flush=True)

def eg_baline(n=100):                  # one set: rnd:binplan, mean win
  data = Tbl(csv(the.file)); b = a = m = 0   # of 100 test rows,
  for f, train, test in folds(data):         # before and after
    plan = binplanner(data, acquireRand(data, train))
    for r in sample(test, min(n, len(test))):
      ref = referee(data, test, r)
      b += data.win(ref(r)); a += data.win(ref(plan(r, k4or8(data))))
      m += 1
  print(setname(), len(data.x), "%.4f %.4f" % (b / m, a / m), flush=True)

# Static explanation (rivals.explain): apply the top j rules to every
# test row, j = 0..8.
def eg_static(js=range(9), n=100):     # 62 sets: gain from top-j rules
  for name, data in each():
    r0, gain, tops = room(data), [0] * len(js), []
    for f, train, test in folds(data):
      rules = explain(data, acquireRand(data, train), train)
      tops.append([c.txt for c, v in rules[:3]])
      for r in sample(test, min(n, len(test))):
        ref = referee(data, test, r)
        for i, j in enumerate(js):
          gain[i] += (ref(r) - ref(edit(r, rules[:j]))) \
                     / r0 / (10 * min(n, len(test)))
    firsts = [t[0] for t in tops]
    top1 = max(set(firsts), key=firsts.count)
    agree = sum(t == top1 for t in firsts) / len(tops)
    print(name, len(data.x), "%.2f" % agree, top1,
          *["%.3f" % g for g in gain], flush=True)

def eg_doseall():  par("--doseline", 8)   # rnd:binplan dose (PyPy)
def eg_kneepall(): par("--kneepline", 8)  # rnd:binplan knee (PyPy)
def eg_baall():    par("--baline", 8)     # before/after (PyPy)
