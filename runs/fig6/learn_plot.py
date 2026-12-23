#!/usr/bin/env python3
# Figs 15/16 redone with the new enuf, in the layout of the originals:
#   COST    nested area-proportional squares, total seconds
#   BENEFIT one line per learner, non-SE and SE drawn apart, with the
#           spread over folds on a strip below, same scale as the means
#   VALUE   rank (cliffs+ks over the per-set means), mean score, mean
#           sd, and what the step up to each row costs in seconds
# Three learners only: enuf, lgbm(100), TabICL. usage: cls|reg out
import csv as C, os, sys, statistics as st
from math import sqrt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:    from enuf.stats import rank as _rank
except ImportError: from enuf import rank as _rank

MODE = sys.argv[1] if len(sys.argv) > 1 else "cls"
OUT  = sys.argv[2] if len(sys.argv) > 2 else f"learn_{MODE}"
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.expanduser("~/gh/balsa-dev/runs")
HI   = True        # both scores now read "higher is better"
INK  = {"enuf": ("#1a7a3a", "s"), "lgbm(100)": ("#2a6fdb", "o"),
        "TabICL": ("#000000", "D")}
LEARN = ["enuf", "lgbm(100)", "TabICL"]
SHOW  = {"enuf": "enuf(c)" if MODE == "cls" else "enuf(r)",
         "lgbm(100)": "lgbm", "TabICL": "TabICL"}

F, SE, secs = {}, {}, dict.fromkeys(LEARN, 0.0)   # folds, corpus, cost
def put(s, k, folds):
  if folds: F.setdefault(s, {})[k] = folds

for ln in open(f"{HERE}/enuf_{MODE}.txt"):        # the new column
  w = ln.strip().split(",")
  SE[w[0]] = w[1] == "se"; secs["enuf"] += float(w[4])
  put(w[0], "enuf", [float(x) if MODE == "cls" else 100 - float(x)
                     for x in w[5].split()])

if MODE == "cls":
  for f in ("nose39-yue.txt", "se61-yue.txt"):
    for ln in open(f"{RUNS}/{f}"):
      w = ln.split()
      if ln.startswith("%folds") and len(w) > 3:        # per-fold rows
        k = {"lgbm": "lgbm(100)", "tabicl": "TabICL"}.get(w[2])
        if k: put(w[1].split("/")[-1], k, [float(x) for x in w[3:]])
      elif ln.startswith("#secs"):
        for k, x in zip(("lgbm(100)", "TabICL"), w[-2:]):
          secs[k] += float(x)
else:
  acc = {}
  for f in ("reg56.csv", "sereg.csv"):
    for r in C.DictReader(open(f"{RUNS}/{f}")):
      for col, k in (("rel_lgbm", "lgbm(100)"), ("rel_tabicl", "TabICL")):
        if r.get(col):
          acc.setdefault((r["data"].split("/")[-1], k), []).append(
            100 - 100 * float(r[col]))
  for (n, k), v in acc.items(): put(n, k, v)
  for f in ("reg56-tabicl.txt", "sereg-tabicl.txt", "lgbm.txt"):
    p = f"{RUNS}/{f}"
    if not os.path.exists(p): continue
    for ln in open(p):
      if ln.startswith("#secs"):
        k = "TabICL" if "tabicl" in f else "lgbm(100)"
        secs[k] += float(ln.split()[-1])

sets = [s for s in F if "enuf" in F[s] and "lgbm(100)" in F[s]]
mu = {(s, k): st.mean(v) for s in sets for k, v in F[s].items()}
sd = {(s, k): (st.stdev(v) if len(v) > 1 else 0)
      for s in sets for k, v in F[s].items()}
# non-SE block first, then SE; within each, ordered by enuf
blocks = [[s for s in sets if not SE.get(s)], [s for s in sets if SE.get(s)]]
for b in blocks: b.sort(key=lambda s: mu[(s, "enuf")], reverse=not HI)

R = _rank({k: [(-1 if HI else 1) * mu[(s, k)] for s in sets if k in F[s]]
           for k in LEARN})

fig = plt.figure(figsize=(13.6, 4.3))
gs  = fig.add_gridspec(2, 3, width_ratios=[1, 3.5, 1.5],
                       height_ratios=[3, 1], hspace=.06, wspace=.25)
axC = fig.add_subplot(gs[:, 0]); axB = fig.add_subplot(gs[0, 1])
axS = fig.add_subplot(gs[1, 1], sharex=axB); axV = fig.add_subplot(gs[:, 2])

# -- COST: the dearest method IS the black panel; the rest are specks
# on its floor, each named by a white label and an arrow (as in Fig 15)
axC.set_facecolor("black")
axC.set_xlim(0, 1); axC.set_ylim(0, 1)
axC.set_xticks([]); axC.set_yticks([])
axC.set_aspect("equal")                # the panel IS the dearest method's
ASP = 1                                # square, so it must be square too
# the square panel floats in the middle of its tall slot, so the
# title goes on the figure, level with the other panels' headings
rank_by_cost = sorted(LEARN, key=lambda k: -secs[k])
big = secs[rank_by_cost[0]]
axC.text(.95, .95, f"{SHOW[rank_by_cost[0]]}\n{big:,.0f}s", color="white",
         ha="right", va="top", fontsize=10, fontweight="bold")
spots = [.10, .46, .70, .88]
for i, k in enumerate(rank_by_cost[1:]):
  side = max(sqrt(secs[k] / big), .02)            # area carries the number
  cx = spots[i]
  axC.add_patch(plt.Rectangle((cx, .05), side, side * ASP, fc=INK[k][0],
                              ec="white", lw=.6))
  # label beside its own arrow, never on top of it
  axC.annotate(f"{SHOW[k]}\n{secs[k]:,.0f}s", xy=(cx + side / 2, .05 + side * ASP),
               xytext=(cx + .04, .62 - .22 * i), color="white", fontsize=9,
               fontweight="bold", ha="left", va="center",
               arrowprops=dict(arrowstyle="->", color="white", lw=.9,
                               shrinkA=6, shrinkB=3,
                               connectionstyle="arc3,rad=-.15"))
# -- BENEFIT: the curves, two blocks ---------------------------------------
x = 0; ticks = []
for bi, b in enumerate(blocks):
  for k in LEARN:
    xs = [x + i for i, s in enumerate(b) if k in F[s]]
    ys = [mu[(b[i - x], k)] for i in xs]
    axB.plot(xs, ys, marker=INK[k][1], ms=2.6, lw=1.4 if k == "enuf" else 1,
             color=INK[k][0], zorder=9 if k == "enuf" else 3,
             label=SHOW[k] if bi == 0 else None)
    axS.vlines(xs, 0, [sd[(b[i - x], k)] for i in xs], color=INK[k][0],
               lw=.8, alpha=.75)
  ticks += [(x + len(b) / 2, ["non-SE", "SE"][bi] + f" ({len(b)})")]
  x += len(b)
  if bi == 0:
    for a in (axB, axS): a.axvline(x - .5, color="black", ls="--", lw=.9)
lo = min(mu[(s, k)] for s in sets for k in F[s])
axB.set_ylim(min(0, 10 * (int(lo / 10) - 1)), 100)
axB.set_ylabel("AUC" if MODE == "cls" else "1 - MAE/MAE(mean), %")
for xc, lab in ticks:
  axB.annotate(lab, xy=(xc, 1.02), xycoords=("data", "axes fraction"),
               ha="center", va="bottom", fontsize=11, fontweight="bold")
axB.legend(fontsize=9, ncol=3, loc="lower left" if HI else "upper left",
           frameon=False)
axB.tick_params(labelbottom=False)
axS.set_ylim(axS.get_ylim()[1], 0); axS.set_ylabel("sd", fontsize=9)
axS.set_xlabel(f"{len(sets)} {'classification' if MODE == 'cls' else 'regression'}"
               " data sets, ordered by enuf's mean, within each block")
for a in (axB, axS): a.spines[["top", "right"]].set_visible(False)

# -- VALUE: the key --------------------------------------------------------
axV.axis("off")
rows = sorted(LEARN, key=lambda k: (R[k], -mu[(sets[0], k)] if False else 0))
rows.sort(key=lambda k: st.mean([mu[(s, k)] for s in sets if k in F[s]]),
          reverse=HI)                  # best mean at the top
axV.set_title("STATISTICS", fontsize=10, fontweight="bold")
hdr = f"{'':<11}{'rank':>5}{'mean':>6}{'sd':>5}{'secs':>10}"
axV.text(0, .88, hdr, family="monospace", fontsize=9,
         transform=axV.transAxes)
prev = None
for i, k in enumerate(rows):
  m = st.mean([mu[(s, k)] for s in sets if k in F[s]])
  d = st.mean([sd[(s, k)] for s in sets if k in F[s]])
  axV.text(0, .88 - .11 * (i + 1),
           f"{SHOW[k]:<11}{R[k]:>5}{m:>6.0f}{d:>5.1f}{secs[k]:>10,.0f}",
           family="monospace", fontsize=9, color=INK[k][0],
           transform=axV.transAxes)
axV.text(0, .88 - .11 * (len(rows) + 2),
         ("AUC, 10 folds; higher is better" if MODE == "cls" else
          "1 - MAE/MAE(predict the mean), 10 folds;\n"
          "100 = perfect, 0 = no better than the mean")
         + "\nranks: cliffs delta + Kolmogorov-Smirnov",
         fontsize=8, color="#222222", transform=axV.transAxes)

pC, pB = axC.get_position(), axB.get_position()
fig.text(pC.x0 + pC.width / 2, pB.y1 + .085, "COST\n(seconds)",
         ha="center", va="top", fontsize=10, fontweight="bold")

out = OUT if os.path.isabs(OUT) else f"{HERE}/{OUT}"
fig.savefig(out + ".png", dpi=160, bbox_inches="tight")
fig.savefig(out + ".pdf", bbox_inches="tight")
print("wrote", out, "|", len(sets), "sets | ranks", R,
      "| secs", {k: round(v) for k, v in secs.items()})
