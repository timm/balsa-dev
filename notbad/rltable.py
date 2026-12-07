#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
rltable: reinforcement learning (CFRL) vs rnd:notbad2, from the
label-sweep run file. Prints a summary, then a LaTeX table.
usage: ./rltable.py ../runs/sweep/rl3k.txt
"""
import sys, statistics as st
from math import comb
from slope import same

def load(f):                           # (set, labels) -> {planner: [g,k,d,t]}
  out = {}
  for l in open(f):
    w = l.split()
    if len(w) < 4 or ":" not in w[3]: continue
    out[w[0], int(w[2])] = {p.replace("binplan", "notbad"): [float(v) for v in vs]
                            for p, *vs in (x.split(":") for x in w[3:])}
  return out

def sign(a, b):                        # two-sided sign test p, ties dropped
  w, l = sum(x > y for x, y in zip(a, b)), sum(x < y for x, y in zip(a, b))
  n = w + l
  return w, l, min(1, 2 * sum(comb(n, i) for i in range(max(w, l), n + 1))
                   / 2 ** n) if n else 1

def rows(R, labels, sets=None):        # one summary row per planner
  keys = sorted(s for s, n in R if n == labels and (sets is None or s in sets))
  out = []
  for p in ("notbad2", "cfrl", "cfrl@k"):
    g = [R[s, labels][p][0] for s in keys]
    b = [R[s, labels]["notbad2"][0] for s in keys]
    w, l, pv = sign(g, b)
    out.append(dict(p=p, n=len(keys), g=st.mean(g), k=st.mean(
      R[s, labels][p][1] for s in keys), t=st.mean(
      R[s, labels][p][3] for s in keys), w=w, l=l, pv=pv,
      same=same(g, b)))
  return out

def main(f):
  R = load(f)
  sub = {s for s, n in R if n in (500, 1000)}
  print(f"{sum(1 for _, n in R if n == 45)} sets at 45 labels; "
        f"{len(sub)} in the label sweep")
  for name, labels, sets in (("all sets", 45, None), ("sweep sets", 45, sub),
                             ("sweep sets", 500, sub),
                             ("sweep sets", 1000, sub)):
    for r in rows(R, labels, sets):
      print(f"{name:10} {labels:5} {r['p']:9} n={r['n']:2} gain {r['g']:.2f}"
            f" changes {r['k']:.1f} secs {r['t']:8.2f} vs notbad2: "
            f"{r['w']}/{r['l']} p={r['pv']:.3f} same={r['same']}")

if __name__ == "__main__": main(sys.argv[1])
