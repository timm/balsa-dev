#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
eg_shoot: planner shoot-outs. eg_xline = one set (the.file), one line;
eg_xall = that, over 62 sets, many at once (par). The rest loop the
62 sets in turn. Every line: set, #x, then planner:gain:changes:far:secs.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
"""
from rig import *
from rivals import *
from cf_tabicl import tabicl
from cf_revise import revise
from cf_dice import dice
from cf_rl import cfrl
from cf_nsga3 import nsga3

NUDGE = {"nudge": (topk, k4or8)}

CF = {"revise": (revise, k4or8),
      "revise@k": (lambda d, l: revise(d, l, True), k4or8),
      "dice": (dice, k4or8),
      "dice@k": (lambda d, l: dice(d, l, True), k4or8)}

CHEAP = {**NUDGE, "rnd:nudge": (rndnudge, k4or8),
         "rnd:static": (rndstatic, k4or8),
         "acq:binplan": (binplanner, k4or8),
         "rnd:binplan": (rndbinplan, k4or8), "nbn": (nbn, k4or8),
         "alves": (alves, k4or8), "xtree": (xtree, allx),
         "random": (randk, k4or8), "hybrid": (hybrid, k4or8)}

# one set, printed per planner ------------------------------------------
def eg_shootout():
  for p, (g, k, d, t) in shootout(Tbl(csv(the.file)), PLANNERS).items():
    print(f"{p:7} win gain {g:+.3f}  changes {k:4.1f}  far {d:.3f}"
          f"  secs {t:.2f}")

# one set, one line -----------------------------------------------------
def eg_shline():     line(PLANNERS)                  # PLANNERS incl. SA
def eg_tabline():    line({**PLANNERS, "tabicl": (tabicl, k4or8)})
def eg_cfline():     line({**NUDGE, "tabicl": (tabicl, k4or8), **CF})
def eg_nsline():     line({**NUDGE, "nsga3": (nsga3, k4or8)})
def eg_allline():    line(CHEAP, n=10 ** 9)          # all test rows
def eg_binplanline():
  line({**NUDGE, "acq:binplan": (binplanner, k4or8),
       "rnd:binplan": (rndbinplan, k4or8)})
def eg_sideline():                     # contrast ablation: 0, 1, 2 sides
  line({f"rnd:binplan{j}": (sided(j), k4or8) for j in (0, 1, 2)})

# Label sweep: every planner gets the.labels random labels (same ones).
def sweepline(planners):
  data = Tbl(csv(the.file))
  show(setname(), data, shootout(data, {"binplan2": (binplanner, k4or8),
                                        **planners}, labels=the.labels),
       the.labels)

def eg_cfsline(): sweepline(CF)        # DiCE, REVISE at the.labels
def eg_rlline():                       # RL counterfactuals (py 3.11)
  sweepline({"cfrl": (cfrl, k4or8),
             "cfrl@k": (lambda d, l: cfrl(d, l, True), k4or8)})

# 62 sets, in turn ------------------------------------------------------
def eg_shootall(): all62(PLANNERS)
def eg_equalk():   all62({"xtree": (xtree, allx),   # XTREE vs top-k at
                          "topk@xk": (xk, allx), **NUDGE})  # its k
def eg_hybrid():   all62({**NUDGE, "hybrid48": (hybrid, k4or8)})
def eg_rndnudge(): all62({**NUDGE, "rnd:nudge": (rndnudge, k4or8)})
def eg_rndstatic():
  all62({**NUDGE, "rnd:nudge": (rndnudge, k4or8),
         "rnd:static": (rndstatic, k4or8)})
def eg_smallk():                       # top-k vs hybrid, k = 1..3
  ps = {}
  for k in (1, 2, 3):
    ps[f"topk{k}"]   = (topk,   lambda d, k=k: k)
    ps[f"hybrid{k}"] = (hybrid, lambda d, k=k: k)
  all62(ps)

# 62 sets, many at once -------------------------------------------------
def eg_taball():     par("--cfline")         # TabICL, DiCE, REVISE (CPython)
def eg_nsall():      par("--nsline")         # NSGA-III (CPython)
def eg_pyall():      par("--shline")         # PLANNERS incl. SA (PyPy)
def eg_binplanall(): par("--binplanline", 8) # nudge vs binplan (PyPy)
def eg_allall():     par("--allline", 8)     # cheap planners, all rows
def eg_sideall():    par("--sideline", 8)    # contrast ablation (PyPy)
def eg_rlall():      par("--rlline", the.jobs, ["--labels", str(the.labels),
                         "--rlsteps", str(the.rlsteps)], cap=24 * 3600)
def eg_cfsall():     par("--cfsline", the.jobs, ["--labels", str(the.labels)],
                         cap=4 * 3600)
