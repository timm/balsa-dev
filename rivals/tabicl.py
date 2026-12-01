#!/usr/bin/env python3 -B
"""tabicl: TabICL on balsa's cached folds, one line per fold.
usage: python3 -B rivals/tabicl.py set.csv cache/set.ids > out/tabicl/set.txt
Same x encoding and secs accounting as rivals/lgbm.py. Heavy: one fold
of a 12,000-row set peaked at 9.4GB, so run few at a time (make J=2).
Env: DEVICE (cpu), TABICL_TIMEOUT secs per fold (900; a timed-out
fold prints nothing), TABICL_CAP rows (20000; bigger sets are skipped,
as in the paper). UNTESTED here: written 2026-11-30 on a machine
without tabicl; the paper's numbers came from tabicl3.py/tabicl_reg.py."""
import os, sys, signal, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import folds as F
from lgbm import matrix
warnings.filterwarnings("ignore")

Device  = os.getenv("DEVICE", "cpu")
Timeout = int(os.getenv("TABICL_TIMEOUT", "900"))
Cap     = int(os.getenv("TABICL_CAP", "20000"))

def _alarm(sig, frame): raise TimeoutError

def main(csv, cache):
  t0 = F.clock()
  head, data, n, all = F.splits(csv, cache)
  if len(data) > Cap:
    print("# %s: %d rows > TABICL_CAP %d, skipped" % (csv, len(data), Cap))
    return
  from tabicl import TabICLClassifier, TabICLRegressor
  k, task = F.goal(head)
  X, _ = matrix(head, data, k)
  y = [r[k] for r in data]
  if task == "reg": y = [v if v == "?" else float(v) for v in y]
  okset = {i for i in range(len(y)) if y[i] != "?"}
  share, name = (F.clock() - t0) / len(all), F.setname(csv)
  signal.signal(signal.SIGALRM, _alarm)
  for j, train, test in all:
    train = [i for i in train if i in okset]
    test  = [i for i in test if i in okset]
    t1 = F.clock()
    signal.alarm(Timeout)
    try:
      if task == "cls":
        m = TabICLClassifier(device=Device, n_jobs=1, random_state=1)
        m.fit(X[train], [y[i] for i in train])
        v = F.aucs([(y[i], dict(zip(m.classes_, p)))
                    for i, p in zip(test, m.predict_proba(X[test]))])
      else:
        m = TabICLRegressor(device=Device, n_jobs=1, random_state=1)
        m.fit(X[train], [y[i] for i in train])
        v = F.mae([y[i] for i in test], m.predict(X[test]))
    except TimeoutError:
      print("# %s fold %d: over %ds" % (name, j + 1, Timeout), flush=True)
      continue
    finally:
      signal.alarm(0)
    F.report("tabicl", task, name, j, n, "auc" if task == "cls" else "mae",
             v, F.clock() - t1 + share)

if __name__ == "__main__": main(*sys.argv[1:3])
