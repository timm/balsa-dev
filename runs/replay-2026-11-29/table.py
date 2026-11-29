#!/usr/bin/env python3 -B
"""table: the four-runtime replay table in TODO.md, from the files here.

Each RUNTIME-DAT.txt is a replay's output with the test row ids cut off:
    data | scores | secs        one line per fold
scores are AUC (1 tree, 30 trees), or MAE (1 tree, 30 trees, predict
the training mean). secs are CPU seconds to fit and predict (1 tree, 30
trees). Made by, for example:
    pypy3  tree_eg.py   --replay    runs/nose39-yue.dat
    luajit balsa_eg.lua --regreplay runs/reg56.dat
Seconds are summed over every fold. Scores are averaged per data set,
then over Figure 2's cohorts (cohort-cls.txt, cohort-reg.txt: the sets
every learner finished). Relative MAE = MAE / MAE(training mean).

usage: python3 -B runs/replay-2026-11-29/table.py
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license"""
import os, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
words = lambda f: set(open(os.path.join(HERE, f)).read().split("\n"))

def read(runtime, dats):
  "Total secs per arm; and per data set, its folds' scores per arm."
  secs, scores = [0, 0], {}
  for dat in dats:
    for line in open("%s/%s-%s.txt" % (HERE, runtime, dat)):
      if line.startswith("#"): continue
      f, a, s = line.split("|")[:3]
      a, s = [float(x) for x in a.split()], [float(x) for x in s.split()]
      secs[0] += s[0]; secs[1] += s[1]
      if len(a) == 3: a = [a[0] / a[2], a[1] / a[2]] if a[2] else None
      if a: scores.setdefault(f, []).append(a)
  return secs, scores

def mean(scores, cohort, k):
  return st.fmean(st.fmean(fold[k] for fold in scores[f])
                  for f in scores if f in cohort)

def main():
  cls, reg = words("cohort-cls.txt"), words("cohort-reg.txt")
  rows = []
  for name, runtime in [("LuaJIT", "luajit"), ("PyPy", "pypy"),
                        ("Lua", "lua"), ("CPython", "python")]:
    cs, ca = read(runtime, ["nose39-yue", "se61-yue"])
    rs, ra = read(runtime, ["reg56", "sereg"])
    rows.append((rs[1], "| %s | %.1f / %.1f | %.2f / %.2f | %.1f / %.1f "
                 "| %.4f / %.4f |" % (name, cs[0], cs[1], mean(ca, cls, 0),
                 mean(ca, cls, 1), rs[0], rs[1], mean(ra, reg, 0),
                 mean(ra, reg, 1))))
  print("| Runtime | Classification CPU s | Mean AUC | Regression CPU s "
        "| Mean relative MAE |\n| --- | ---: | ---: | ---: | ---: |")
  for _, row in sorted(rows): print(row)

if __name__ == "__main__": main()
