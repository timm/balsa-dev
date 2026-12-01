# TODO

## Harness: run lots of egs (started 2026-11-29)

Goal: balsa, LightGBM, TabICL and anything else meet the exact same
train/test splits, run in parallel from a Makefile, without losing
LuaJIT's speed (read + bin a set once, loop folds in RAM).

Done:
- [x] `CONTRIBUTE.md`: the Lua coding conventions.
- [x] `balsa.lua` config is its help string; `the = settings(help)`.
- [x] `balsa_eg.lua`: help string, 6-line `cli`, ordered `eg` table,
  `--all` (each test from default settings and the seed, exit 1 on
  any fail), 30 tests in the order the code is explained.
- [x] Folds: private `Rand`, `xval`, `--makecache` (ids file with a
  `#N= m= n= seed=` header), `cached` (stale header fails), `splits`
  (train/test rows from `-c FILE`, else made in RAM). Python reads the
  same ids and gets the same rows.

Next:
- [x] **`--run`**: balsa (1 tree, then 30) over `splits()`, one line
  per fold and arm: `learner task set rep fold metric value secs`.
  Secs = fit + predict CPU + the fold's share of read + bin. Task
  comes from the target column ("Y!" is a numeric class: regression).
- [x] **Makefile harness.** `make test`, `make cache`, `make run`
  (`Task=classify|regression|optimize`, `Sets=...`, `J=...`).
  `cache/.folds` stamps the fold settings, so a new `Folds=` remakes
  the caches, then the results; ids files rewrite only on change;
  `.DELETE_ON_ERROR`, `-k`. All 120 classify sets: 88 s wall, 10 jobs.
  Caveat: make 3.81 sees one-second timestamps.
- [x] **Python side.** `rivals/folds.py` reads `cache/<set>.ids`
  (stale N fails), mirrors balsa's csv, aucs, mae and line format.
  `rivals/lgbm.py` uses it (diabetes 79.66 vs the paper's 79.6);
  `rivals/tabicl.py` likewise but UNTESTED (no tabicl on this
  machine). `rivals/rivals.mk` holds their rules;
  `make run Learners="balsa lgbm"`.
- [x] **Three-file split.** `balsa_paper.lua` holds `--replay`,
  `--regreplay` and `--optimize` (was `active.lua`, now removed);
  `balsa.lua` gained `TBL.add`/`mids`, `SYM.mid`, the `NUM.add` guard,
  `gap`, `distx`, `acquire`, `byKnn` and their knobs. All 1,794
  replay scores and 16 active arms byte-identical before/after.
- [x] **Eval in eg.** `auc`/`aucs` now in `balsa_eg.lua`; new
  `confusion(wps)`: per class pd, pf, prec (0..100). Not yet in
  `--run`'s output lines.
- [x] **Quick start for new users.** `../balsa` is Lua only now:
  balsa.lua, balsa_eg.lua, CONTRIBUTE.md, data/ (3 small sets),
  README quick start, `.gitattributes` eol=lf; `make install` (brew
  or apt), `make test`, `make demo`, `make data` (moot at pinned
  49fcd78). `make package` here copies Lua + docs there.
- [x] **CI.** `../balsa/.github/workflows/test.yml`: make test under
  luajit and lua, ubuntu + macos. Green 2026-11-30.
- [ ] **LuaRocks.** A rockspec, if balsa should ship as a rock
  (decision pending).

## Paper loose ends

Found during the balsa -> tree rename (2026-11-27), left alone so that
commit stayed a pure rename.

- [x] **xcolor option clash** (DONE 2026-11-30: xcolor[table] now
  loads before tikz; 0 errors. Committed in jssclose, not pushed to
  Overleaf.) Was: `~/gh/jssclose` has
  "Option clash for package xcolor" (main.log line ~512), and it
  predates the rename. Overleaf tolerates it; `make pdf` there (latexmk
  `-halt-on-error`) stops on it. Without halt-on-error there are 64
  `!` errors, all downstream of it.
- [x] **regression.tex is stale.** (DONE: re-run; only fried/mv swap.) `make regtex` would change "264
  lines" to "293 lines" (the learner has grown) and reorder the
  ten-set list (`fried` moves before `mv`). Re-run `make regtex` and
  check the diff.
- [x] **tree(30) seconds disagree.** (DONE: the tables say 17.3 s
  general, 16.3 s SE; fig1's 33.6 is their sum. main.tex now says
  17 s / 16 s, ratios 1,600 and 350.) Was: main.tex (line ~387) says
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

## Todo (2026-11-30)

1. **The luajit-vs-pypy comparison is not yet fair.** The Lua learner
   had two optimization rounds (pooled cut-search scratch, then the
   plain-table rewrite) before its timings were redone; tree.py has had
   none -- it is written for the paper's line count, not for pypy. The
   committed replay table therefore measures implementation maturity as
   much as runtime. To settle it: a tree_fast.py (separate file; the
   293-line artifact stays as published) given the same class of
   mechanical tricks, then the same interleaved minimum-of-runs replay.
   DONE 2026-11-30, sample of 6 cls + 6 reg sets on one machine:
   tree_fast.py (pooled cut scratch, inlined split/walk; scores
   byte-identical to tree.py) runs 1.3x (cls) and 2.1x (reg) faster
   under pypy -- so the old table did flatter Lua -- but luajit still
   beats the optimized pypy by 2.1x (cls) and 1.6x (reg).  The
   headline stands with a smaller margin.  Full-corpus pass still
   open; small sets flatter luajit.
   DROPPED 2026-11-30: tree_fast.py moved to attic/; tree.py is
   the only Python learner.

2. **Packaging for others.** Split the LightGBM and TabICL harness
   rules into their own Makefile include files; clean up balsa_eg
   (tree_eg) to the standard of the learner itself; bring all the Lua
   up to the CONTRIBUTE principles.
   PARTLY DONE 2026-11-30: LightGBM/TabICL rules in rivals/rivals.mk.
   DONE 2026-11-30: CONTRIBUTE pass over balsa.lua, balsa_eg.lua,
   balsa_paper.lua (75 cols, one assert per test, tests in source
   order, `label` -> `ask` so `label` keeps its one meaning). All
   replays byte-identical under luajit and lua.

3. **Paper refs still broken** (pre-existing): `fig:loc` (price.tex,
   from price.py; sesoi.py too) and `tab:regfolds` (regression.tex,
   from regsection.tmpl) name a figure and table that were cut.
