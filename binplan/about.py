#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
binplan: planning with bins. Label a few rows; score each attribute's
bins by best/rest pairs; plan a row by moving it into the top bins.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license

usage: ./binplan.py [--key value ...] [--demo | --map]
         e.g. ./binplan.py --file data.csv --map
       ./binplan_eg.py [--key value ...] [--name ...]
  --key value sets the.key; --name runs test_name() or eg_name().

Options, data (data.py):
  seed=1234567891   random number seed
  p=2               Minkowski exponent for distance
  file=~/gits/moot/optimize/misc/auto93.csv

Options, binplan (binplan.py):
  labels=45         rows to label
  bins=5            bins per numeric column (equal frequency)
  k=0               items of the list to apply (0 = 4 or 8, by #x)

Options, acquire and the other planners (slope.py):
  warm=4            random labels to start
  budget=50         labels in all
  check=5           labels spent checking the top of the test set
  pool=256          unlabelled rows to choose from
  bexp=.5           best = top (labelled rows)^bexp
  cf=.5             plan: chance each attribute is changed
  f=.5              plan: step size
  cands=32          plan: mutants tried per row
  near=128          oracle: test rows searched for a neighbour
  leaf=4            tree: fewest rows in a leaf
  rlsteps=10000     reinforcement learner: training steps per fold
  jobs=4            data sets run at once (the --...all runners)
"""
if __name__ == "__main__": print(__doc__)
