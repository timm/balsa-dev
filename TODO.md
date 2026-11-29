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

## Figure 2 replay on one machine (2026-11-28)

Replayed the paper's 1,790 recorded 5x2 folds using `tree.py` under
CPython 3.14.7 and PyPy 8.0.0, and `tree1.lua` under Lua 5.5.1 and
LuaJIT 2.1.1779665312. The folds came from
`runs/nose39-yue.dat`, `runs/se61-yue.dat`, `runs/reg56.dat`, and
`runs/sereg.dat`. Each row below lists the single tree first and the
30-tree forest second in every pair.

| Runtime | Classification CPU s | Mean AUC | Regression CPU s | Mean relative MAE |
| --- | ---: | ---: | ---: | ---: |
| PyPy | 11.6 / 33.7 | 71.76 / 82.43 | 6.5 / 81.7 | 0.5905 / 0.5014 |
| LuaJIT | 16.4 / 43.6 | 72.15 / 82.41 | 14.9 / 208.7 | 0.5879 / 0.5014 |
| Lua | 48.6 / 133.4 | 72.15 / 82.41 | 39.7 / 592.8 | 0.5879 / 0.5014 |
| CPython | 55.0 / 176.3 | 71.90 / 82.45 | 59.5 / 887.5 | 0.5905 / 0.5014 |

CPU totals cover fitting and prediction across all 100 classification
and 79 regression datasets. Classification timings also include AUC
calculation. Score means use Figure 2's common cohorts of 98 and 69
datasets, respectively. Relative MAE divides the model's held-out MAE
by the held-out MAE of predicting the training-fold mean.

PyPy was fastest on both tasks. For the 30-tree forest it was 1.30x
faster than LuaJIT on classification and 2.55x faster on regression.
Lua and LuaJIT matched on every fold score. CPython and PyPy matched
on regression to rounding precision. Some classification folds
differed substantially, with a maximum gap of 48.9 AUC points on a
single-tree fold of `solar.flare2`.
