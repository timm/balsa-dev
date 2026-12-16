# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
fmap: 1nn(30). Thirty voters, each a small index over its own rows and
columns; one learner for classification and for regression.

cap   : keep few training rows (tree.py's capped): CAP per class when
        classifying, RCAP in all when regressing.
weigh : regressing, score each column by the share of the numeric
        target's variance its bins explain (classifying, all columns
        weigh the same). Distance is over tree.py's
        bin labels: numerics differ by (a-b)/(bins-1), symbols by
        same-or-not.
voter : 30 times: take half the capped rows; draw sqrt(|x|) columns, in
        proportion to those scores; index the rows over those columns:
          pick any row as a pole, sort the rows by distance to it, cut
          at the median, recurse on both halves until `stop` rows or
          fewer remain.
vote  : a test row walks each voter's index to a leaf.
        classify: stop=4, take the leaf's class shares.
        regress : stop=16, take the y of the leaf's nearest row (of 16
                  at most: tied rows can make a leaf huge), where near
                  is now over ALL columns, weighted by their score.
        Thirty answers, averaged.

What was tried and dropped, each for no loss in AUC over 98 data sets:
two far poles chosen from 20 random pairs (any one row does as well);
1nn inside the leaf (the leaf's class shares do as well, with no
distance computed); a sample to build the index and a second pass to
fill it (the cap makes the rows few enough to index them all);
weighing columns by their mutual information with the class (80.95
AUC weighted, 80.77 not; 21 sets better, 15 worse, 62 tied).
What was tried and kept: without its own index and its own columns per
voter the ensemble is no better than one tree (72 AUC, not 81).
Regression is not so forgiving: a leaf's mean y is far worse than its
nearest row's y, and the voter's own few columns are too blunt to find
that row (error .63, .55 and .52 of the lazy learner's, over 79 sets).

usage: pypy3 -B fmap.py --replay F.dat [k n]     AUCs on recorded folds
       pypy3 -B fmap.py --regreplay F.dat [k n]  MAEs on recorded folds
       (k n: do only the sets whose index mod n is k, for parallel runs)
       python3 -B fmap.py --table OLD.txt part ...  parts -> a run table
       python3 -B fmap.py --regtable part ...       parts -> a csv
"""
# (c) 2026 Tim Menzies <timm@ieee.org>, MIT license
import os, sys, time, random
from collections import Counter
from math import ceil, sqrt
from tree import the, Sym, capped, aucs, srand
from tree_eg import foldsof, mootdir, datroot, goalcol, mae

# VOTERS is settable so 1nn(1) can be run against the same folds:
#   FMAP_VOTERS=1 python3 -B fmap.py --replay ...
VOTERS = int(os.environ.get("FMAP_VOTERS", 30))
TAG    = "fmap%d%s" % (VOTERS,
                       "all" if os.environ.get("FMAP_ALLCOLS") else "")
CAP, RCAP = 200, 1000


def eta(rows, c, y):
  "Share of y's variance that column c's bins explain."
  g = {}
  for r in rows:
    s, v = g.setdefault(r.labels[c], [0, 0, 0]), y(r)
    s[0] += 1; s[1] += v; s[2] += v * v
  var = lambda n, s, q: q - s * s / n
  tot = [sum(s[i] for s in g.values()) for i in range(3)]
  return max(0, 1 - sum(var(*s) for s in g.values()) / (var(*tot) + 1e-32))


def distance(cols):
  "cols = (column, scale)s. Returns a distance over two rows' bin labels."
  def dist(u, v):
    d = 0.0
    for c, s in cols:
      x = abs(u[c] - v[c]) * s
      d += x * x if x < 1 else 1
    return d
  return dist


def grow(rows, dist, stop, leaf, rnd):
  "Node = (pole, cut, near, far). Leaf = leaf(its rows)."
  a = rnd.choice(rows).labels
  d = lambda r: dist(a, r.labels)
  rows = sorted(rows, key=d)
  cut = d(rows[len(rows) // 2])
  if len(rows) <= stop or cut == d(rows[0]): return leaf(rows)
  return (a, cut,
          grow([r for r in rows if d(r) < cut], dist, stop, leaf, rnd),
          grow([r for r in rows if d(r) >= cut], dist, stop, leaf, rnd))


def fmap(z, w, train, tests, stop, leaf, rnd):
  "Thirty times: for each test row, yield (its number, the leaf it finds)."
  for _ in range(VOTERS):
    cols = sorted(z, key=lambda c: rnd.random() ** (1 / w[c]))
    # FMAP_ALLCOLS=1: index on every x column, not sqrt(|x|) of them
    keep = len(z) if os.environ.get("FMAP_ALLCOLS") else ceil(sqrt(len(z)))
    dist = distance([(c, z[c]) for c in cols[-keep:]])
    root = grow(rnd.sample(train, len(train) // 2), dist, stop, leaf, rnd)
    for j, t in enumerate(tests):
      node = root
      while isinstance(node, tuple):
        node = node[2] if dist(node[0], t.labels) < node[1] else node[3]
      yield j, node


def scales(tb):
  "Per x column, what one bin's difference is worth."
  return {c.at: 1 if isinstance(c, Sym) else 1 / (the.bins - 1)
          for c in tb.cols.x}


def classify(tb, train, tests, rnd):
  "(want, votes) per test row: the mean of thirty leaves' class shares."
  kl, z = tb.cols.klass.at, scales(tb)
  y = lambda r: r.labels[kl]
  train = capped(train, y, CAP, True)
  w = {c: 1 for c in z}
  share = lambda rows: {k: m / len(rows)
                        for k, m in Counter(map(y, rows)).items()}
  out = [[0] * tb.nk for _ in tests]
  for j, shares in fmap(z, w, train, tests, 4, share, rnd):
    for k, s in shares.items():
      if k >= 0: out[j][k] += s / VOTERS
  return [(y(t), h) for t, h in zip(tests, out)]


def regress(tb, y, train, tests, rnd):
  "A guess per test row: the mean y of thirty leaves' nearest rows."
  z, train = scales(tb), capped(train, y, RCAP)
  w = {c: eta(train, c, y) + 1e-3 for c in z}
  top = max(w.values())
  near = distance([(c, z[c] * sqrt(w[c] / top)) for c in z])
  some = lambda rows: rnd.sample(rows, min(16, len(rows)))
  out = [0] * len(tests)
  for j, rows in fmap(z, w, train, tests, 16, some, rnd):
    t = tests[j].labels
    out[j] += y(min(rows, key=lambda r: near(r.labels, t))) / VOTERS
  return out


def folds(dat, root, k, n):
  "Recorded folds, a fresh seed per data set, only sets k mod n."
  seen, rnd = [], None
  for f, tb, test, train, _ in foldsof(dat, root):
    if f not in seen:
      seen.append(f); srand(the.seed); rnd = random.Random(1)
    if (len(seen) - 1) % n == k: yield f, tb, test, train, rnd


def replay(dat, k=0, n=1):
  "One line per recorded fold: set|auc |secs |. Same folds as tree_eg."
  for f, tb, test, train, rnd in folds(dat, mootdir("classify"), k, n):
    t0 = time.process_time()
    auc = aucs(classify(tb, train, test, rnd))
    print("%s|%.3f |%.3f |" % (f, auc, time.process_time() - t0),
          flush=True)


def regreplay(dat, k=0, n=1):
  "One line per recorded fold: set|mae rel |secs |; rel = mae/lazy mae."
  for f, tb, test, train, rnd in folds(dat, datroot(dat), k, n):
    at = goalcol(tb).at
    y = lambda row: row[at]
    test = [r for r in test if y(r) != "?"]
    train = [r for r in train if y(r) != "?"]
    mu = sum(map(y, train)) / max(1, len(train))
    want = [y(r) for r in test]
    t0 = time.process_time()
    got = regress(tb, y, train, test, rnd)
    secs = time.process_time() - t0
    a, b = mae(want, got), mae(want, [mu] * len(want))
    print("%s|%.4g %.4f |%.3f |" % (f, a, a / (b + 1e-32), secs),
          flush=True)


def table(old, parts):
  "Replay lines -> a run table allplot.py reads, for OLD's sets only."
  F, secs = {}, 0.0
  for p in parts:
    for l in open(p):
      f, auc, s, _ = l.split("|")
      F.setdefault(f, []).append("%.1f" % float(auc))
      secs += float(s)
  print("#data %s\n#secs (all data) %.1f" % (TAG, secs))
  for f in dict.fromkeys(l.split()[1] for l in open(old)
                         if l.startswith("%folds")):
    print("%folds", f, TAG, *F[f])


def regtable(parts):
  "Regreplay lines -> the csv allplot.py reads; total secs to stderr."
  n, secs = Counter(), 0.0
  print("data,fold,rel_" + TAG)
  for p in parts:
    for l in open(p):
      f, a, s, _ = l.split("|")
      print("%s,%d,%s" % (f, n[f], a.split()[1])); n[f] += 1
      secs += float(s)
  print("secs %.1f" % secs, file=sys.stderr)


if __name__ == "__main__":
  a = sys.argv[1:]
  if a[:1] == ["--replay"]: replay(a[1], *map(int, a[2:4]))
  elif a[:1] == ["--regreplay"]: regreplay(a[1], *map(int, a[2:4]))
  elif a[:1] == ["--table"]: table(a[1], a[2:])
  elif a[:1] == ["--regtable"]: regtable(a[1:])
  else: print(__doc__)
