# TODO

Found during the balsa -> tree rename (2026-11-27), left alone so that
commit stayed a pure rename.

- [ ] **xcolor option clash in the paper.** `~/gh/jssclose` has
  "Option clash for package xcolor" (main.log line ~512), and it
  predates the rename. Overleaf tolerates it; `make pdf` there (latexmk
  `-halt-on-error`) stops on it. Without halt-on-error there are 64
  `!` errors, all downstream of it.
- [ ] **regression.tex is stale.** `make regtex` would change "264
  lines" to "293 lines" (the learner has grown) and reorder the
  ten-set list (`fried` moves before `mv`). Re-run `make regtex` and
  check the diff.
- [ ] **tree(30) seconds disagree.** main.tex (line ~387) says
  tree(30) runs the 39 general sets in 32 s, but the nose figure
  (`ens-tree-nose.pdf`) shows 17 s and `fig1.py` prints 33.6 s. Pick
  one measure, then fix the text or the figure.

## Figure 2 replay on one machine (2026-11-29)

Replayed the paper's 1,790 recorded 5x2 folds using `tree.py` (through
`tree_eg.py`) under CPython 3.13.0rc1 and PyPy 7.3.23, and `balsa.lua`
(through `balsa_eg.lua`) under Lua 5.5.1 and LuaJIT 2.1.1788856981, on
an Apple M4 laptop, on battery. One runtime after another, nothing in
parallel, one pass each. The folds came from `runs/nose39-yue.dat`,
`runs/se61-yue.dat`, `runs/reg56.dat`, and `runs/sereg.dat`. Each row
below lists the single tree first and the 30-tree forest second in
every pair. Rows are sorted by the regression forest's time.

| Runtime | Classification CPU s | Mean AUC | Regression CPU s | Mean relative MAE |
| --- | ---: | ---: | ---: | ---: |
| LuaJIT | 5.9 / 28.5 | 72.04 / 82.38 | 5.8 / 79.0 | 0.5876 / 0.5002 |
| PyPy | 11.6 / 33.2 | 71.76 / 82.43 | 14.3 / 196.2 | 0.5905 / 0.5014 |
| Lua | 32.5 / 93.2 | 72.04 / 82.38 | 28.4 / 425.9 | 0.5876 / 0.5002 |
| CPython | 85.0 / 267.5 | 71.90 / 82.45 | 86.5 / 1305.3 | 0.5905 / 0.5014 |

The per-fold scores and seconds behind this table are in
`runs/replay-2026-11-29/` (one file per runtime and fold file, test row
ids cut off); `python3 -B runs/replay-2026-11-29/table.py` rebuilds the
table from them.

CPU totals cover fitting and prediction across all 100 classification
and 79 regression datasets. Classification timings also include AUC
calculation. Score means use Figure 2's common cohorts of 98 and 69
datasets, respectively. Relative MAE divides the model's held-out MAE
by the held-out MAE of predicting the training-fold mean.

LuaJIT was fastest on both tasks. For the 30-tree forest it was 1.16x
faster than PyPy on classification and 2.5x faster on regression.
Timing noise is about 15%: a second pass of the regression folds gave
PyPy 14.0 / 193.3 and LuaJIT 4.5 / 66.3.

Lua and LuaJIT matched on every fold score. CPython and PyPy matched
on regression to rounding precision (2 of 1,580 scores differ, by at
most 0.001). On classification 469 of 2,000 scores differ, with a
maximum gap of 48.9 AUC points on a single-tree fold of `solar.flare2`.
The Lua and Python learners score slightly differently from each other
because `balsa.lua` keeps a table's rows last-first, so its trees see
the training rows in a different order.

This replaces a 2026-11-28 table, measured on another machine (CPython
3.14.7, PyPy 8.0.0) with the older `tree1.lua`, in which PyPy led and
LuaJIT's forest took 43.6 s and 208.7 s. Since then the Lua learner
reuses its per-bin summaries instead of building about twenty per
column per node, walks trees without a call per node, and no longer
runs string patterns in `Col`. Its replay rig was not kept, so
`balsa_eg.lua` is a fresh port of `tree_eg.py`'s `--replay` and
`--regreplay`; the scores above come from it.
