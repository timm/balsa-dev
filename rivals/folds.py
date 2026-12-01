"""folds: read balsa's fold cache, so every Python learner meets the
same train/test rows as balsa_eg.lua --run, and writes the same lines.

  cache/<set>.ids   "#N=768 m=5 n=2 seed=..." then one line per fold:
                    0-based csv row ids (header not counted) of its test
                    rows; train is every other row.
  out line          learner task set rep fold metric value secs

Standard library only; numpy etc. belong to the learners."""
import os, re, time

def rows(file):
  "csv cells, as balsa's csv(): trimmed, blank lines skipped, ? kept"
  out = []
  for line in open(os.path.expanduser(file)):
    line = line.replace("\r", "").strip()
    if line: out.append([c.strip() for c in line.split(",")])
  return out

def ids(file, n=None):
  "test-id lists from a cache file; n = data rows, checked vs header"
  lines = open(file).read().splitlines()
  head = dict(re.findall(r"(\w+)=(\d+)", lines[0]))
  if n is not None and int(head["N"]) != n:
    raise ValueError("stale cache %s: N=%s, csv has %d rows"
                     % (file, head["N"], n))
  return int(head["n"]), [[int(x) for x in l.split()] for l in lines[1:]]

def splits(csv, cache):
  "head, data rows, nfolds, then (j, train ids, test ids) per fold"
  raw = rows(csv)
  head, data = raw[0], raw[1:]
  n, all = ids(cache, len(data))
  out = []
  for j, test in enumerate(all):
    held = set(test)
    out.append((j, [i for i in range(len(data)) if i not in held], test))
  return head, data, n, out

def goal(head):
  "the class column (ends in !), else the first goal (+/-); and its task"
  for i, h in enumerate(head):
    if h.endswith("!"): return i, "reg" if h[0].isupper() else "cls"
  for i, h in enumerate(head):
    if h[-1] in "+-": return i, "reg"

def report(learner, task, set, j, n, metric, v, secs):
  print("%s %s %s %d %d %s %.4f %.4f" % (learner, task, set, j // n + 1,
        j % n + 1, metric, v, secs), flush=True)

def setname(csv):
  return os.path.basename(csv)[:-4]

def auc(pos, neg):
  "how often a pos outscores a neg, ties half (as balsa_eg's auc)"
  if not pos or not neg: return None
  neg = sorted(neg)
  import bisect
  s = sum((bisect.bisect_left(neg, p) + bisect.bisect_right(neg, p)) / 2
          for p in pos)
  return s / (len(pos) * len(neg))

def aucs(wps):
  "[(want, {class: share})] -> per-class auc weighted by rows, 0..100"
  n = total = 0
  for c in {k for _, d in wps for k in d}:
    pos = [d.get(c, 0) for w, d in wps if w == c]
    neg = [d.get(c, 0) for w, d in wps if w != c]
    a = auc(pos, neg)
    if a is not None: n += len(pos); total += len(pos) * a
  return 100 * total / max(n, 1)

def mae(want, got):
  return sum(abs(w - g) for w, g in zip(want, got)) / max(1, len(want))

def matrix(head, data, k):
  """x matrix (nums float, syms category codes), and the category cols.
  numpy only: lightgbm and torch each bring their own OpenMP, and
  importing both in one process kills it silently on macOS."""
  import numpy as np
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

clock = time.process_time   # CPU seconds, like Lua's os.clock
