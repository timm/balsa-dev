#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
binplan_eg: run any experiment or test for the binplan paper.
usage: ./binplan_eg.py [--key value ...] [--name ...]
  --name runs test_name() or eg_name() (seed reset first);
  --key value sets the.key; --all runs all tests.

Where things live (one idea per file):
  data.py      columns, tables, labels      binplan.py  the method
  slope.py     acquire, planners, stats     xtree.py    XTREE-lite
  rivals.py    cheap rival planners         cf*.py      heavy rivals
  rig.py       folds, shoot-out, reports    tests.py    test_*
  eg_shoot.py  planner shoot-outs           eg_dose.py  more = better?
  eg_maps.py   how stable is the map?       eg_bingo.py BINGO
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
"""
import sys
from eg_shoot import *
from eg_dose import *
from eg_maps import *
from eg_bingo import *
from tests import *

def cli(args):
  while args:
    k = args.pop(0).lstrip("-")
    fn = globals().get(f"test_{k}") or globals().get(f"eg_{k}")
    if fn: seed(the.seed); fn()
    elif k in the: the[k] = thing(args.pop(0))
    else: print(f"?? unknown: {k}", file=sys.stderr)

if __name__ == "__main__": cli(sys.argv[1:])
