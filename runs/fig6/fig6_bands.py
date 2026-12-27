#!/usr/bin/env python3
# A new figure in the three-panel form of notbad_planners.png (the
# paper's planner shoot-out), with different rows: enuf plus the eight
# rerun planners. Left: rig + taxonomy dots (Drives, Lands, from
# tab:planners). Middle: mean win gain +- sd/sqrt(n), banded by
# enuf.rank (cliffs + ks). Right: run time as multiples of enuf,
# log scale, labelled with secs per set. Writes NEW files only.
import glob, os, sys
from math import sqrt, log10
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:    from enuf.stats import rank as _rank
except ImportError: from enuf import rank as _rank

HERE = os.path.dirname(os.path.abspath(__file__))
SQ = .42        # gap between the taxonomy squares
EXCLUDE = {"alves", "cfrl"}   # cfrl appears only below the line
G, T = {}, {}
for f in glob.glob(f"{HERE}/fig6_*.txt"):
  for ln in open(f):
    ws = ln.split()
    if len(ws) < 3: continue
    for cell in ws[2:]:
      p, g, k, d, t = cell.split(":")
      if p in EXCLUDE: continue
      G.setdefault(p, []).append(float(g))
      T.setdefault(p, []).append(float(t))

R = _rank({p: [-g for g in gs] for p, gs in G.items()})
def q(gs, pct):
  gs = sorted(gs); return gs[int(pct * (len(gs) - 1))]
# mean, with half a standard deviation either side: the bar spans one
# sd in total, symmetric about the mean.  It is the spread ACROSS data
# sets, not the error of the mean, so it says how differently these
# planners behave from table to table.
mean = lambda gs: sum(gs) / len(gs)
def sd(gs):
  m = mean(gs)
  return (sum((g - m) ** 2 for g in gs) / max(1, len(gs) - 1)) ** .5
mu  = {p: mean(gs) for p, gs in G.items()}
q25 = {p: mean(gs) - .5 * sd(gs) for p, gs in G.items()}
q75 = {p: mean(gs) + .5 * sd(gs) for p, gs in G.items()}
secs = {p: sum(ts) / len(ts) for p, ts in T.items()}
order = sorted(G, key=lambda p: (R[p], -mu[p]))

# below the line: the bigger label budgets. Not ranked, not compared --
# 12 sets only, so their means do not sit on the others' scale.
EXTRA = []                                   # (label, budget, gains, secs)
SRC = "/Users/timm/gh/balsa-dev/runs/sweep/rl3k.txt"
keep = {l.split("/optimize/")[-1].strip()[:-4] for l in open(HERE+"/sets60.txt")}
for b in ("1000",):
  gs, ts = [], []
  for ln in open(SRC):
    ws = ln.split()
    if len(ws) < 4 or ws[2] != b or ws[0] not in keep: continue
    for c in ws[3:]:
      if c.startswith("cfrl:"):
        gs += [float(c.split(":")[1])]; ts += [float(c.split(":")[4])]
  if gs: EXTRA += [("cfrl", b, gs, ts)]
for lab, b, gs, ts in EXTRA:
  k = f"{lab}@{b}"
  mu[k], q25[k], q75[k] = mean(gs), mean(gs)-.5*sd(gs), mean(gs)+.5*sd(gs)
  secs[k] = sum(ts)/len(ts); TAXB = None
bands = max(R.values())
col = {p: plt.cm.RdYlGn_r((R[p] - 1) / (bands - 1)) for p in order}

# taxonomy, from tab:planners (enuf = scored bins, as rnd:notbad2)
CATS = ["contrast", "attention", "reward", "search-based", "baseline"]
TAX = {"enuf":   ("contrast", "destination"),
       "cfrl":   ("reward", "boundary"),
       "tabicl": ("attention", "best guess"),
       "alves":  ("baseline", "destination"),
       "sa":     ("search-based", "best guess"),
       "nsga3":  ("search-based", "best guess"),
       "xtree":  ("contrast", "destination"),
       "dice":   ("contrast", "boundary"),
       "lgbm":   ("attention", "best guess"),
       "random": ("baseline", None),
       "revise": ("contrast", "boundary")}

fig, (axL, axM, axR) = plt.subplots(
  1, 3, figsize=(13.5, 4.6), width_ratios=[1.0, 1.45, 1.1])
xtra = [f"{lab}@{b}" for lab, b, _, _ in EXTRA]
rows = order + xtra                        # ranked rows, then the extras
ys   = list(range(len(rows), 0, -1))
yR   = ys[:len(order)]                     # the ranked ones
yX   = ys[len(order):]                     # below the line
TOP  = len(rows)

# -- left: rig + taxonomy dots -------------------------------------------
for y, p in zip(ys, rows):
  base_p = p.split("@")[0]
  axL.annotate(p.split("@")[1] if "@" in p else "45", (-.8, y),
               va="center", ha="center", fontsize=9)
  for i, c in enumerate(CATS):
    hit = c in TAX[base_p]
    axL.scatter(i * SQ, y, marker="s", s=55,
                color="#222222" if hit else "#e6e6e6", zorder=3)
if yX: axL.axhline(yX[0] + .5, color="black", lw=1.1)
axL.set_yticks(ys); axL.set_yticklabels(rows, fontsize=10)
axL.set_xticks([i * SQ for i in range(len(CATS))])
axL.set_xticklabels(CATS, rotation=45, ha="left", fontsize=8)
axL.xaxis.set_ticks_position("top")
# anchored at the axis top, exactly where the tick labels start, so
# its baseline is flush with "contrast", "attention", ...
axL.annotate("budget", xy=(-.85, 1.015),
             xycoords=("data", "axes fraction"), ha="left", va="bottom",
             fontsize=8, rotation=45, rotation_mode="anchor")
axL.set_xlim(-1.4, (len(CATS) - 1) * SQ + .5)
axL.set_ylim(.4, TOP + 1.3)
for s in axL.spines.values(): s.set_visible(False)
axL.tick_params(length=0)

# -- middle: banded gains --------------------------------------------------
for y, p in zip(yR, order):
  axM.errorbar(mu[p], y, xerr=[[mu[p]-q25[p]], [q75[p]-mu[p]]], fmt="o", ms=6, color="dimgray",
               mfc=col[p], mec="dimgray", capsize=2, lw=1)
  axM.annotate(f"{mu[p]:.2f}", (q75[p] + .015, y),
               va="center", fontsize=9)
prev = None
for y, p in zip(yR, order):
  if prev is not None and R[p] != prev:
    axM.axhline(y + .5, color="gray", lw=.7, ls=":")
  if R[p] != prev:
    axM.annotate(f"rank={R[p]}", (.99, y), va="center", ha="right",
                 fontsize=9, color="gray")
  prev = R[p]
if yX:                                     # the line, then the extras
  axM.axhline(yX[0] + .5, color="black", lw=1.1)
  for y, p in zip(yX, xtra):
    axM.errorbar(mu[p], y, xerr=[[mu[p]-q25[p]], [q75[p]-mu[p]]],
                 fmt="o", ms=6, color="dimgray", mfc="white",
                 mec="dimgray", capsize=2, lw=1)
    axM.annotate(f"{mu[p]:.2f}", (q75[p] + .015, y), va="center",
                 fontsize=9)
axM.set_yticks(ys); axM.set_yticklabels(rows, fontsize=10)
axM.set_xlim(-.05, 1.0); axM.set_ylim(.4, TOP + .9)
axM.set_xlabel("mean win gain $\\pm$ half a standard deviation", fontsize=9)
axM.set_title("above the line: 60 sets, ranked (green best → red\nworst); below: 12 sets, more labels, not ranked",
              fontsize=9)
axM.spines[["top", "right"]].set_visible(False)

# -- right: run time, multiples of enuf ------------------------------------
base = secs["enuf"]
for y, p in zip(ys, rows):
  m = max(secs[p] / base, .02)
  axR.barh(y, m, height=.55, color="#8a9199")
  lab = f"{secs[p]:.2f}" if secs[p] < 10 else f"{secs[p]:,.0f}"
  axR.annotate(lab, (max(m, .03) * 1.6, y), va="center", fontsize=9)
axR.set_xscale("log")
axR.axvline(1, color="gray", lw=.7, ls=":")
if yX: axR.axhline(yX[0] + .5, color="black", lw=1.1)
axR.set_yticks(ys); axR.set_yticklabels(rows, fontsize=10)
axR.set_xlim(.02, 3e4); axR.set_ylim(.4, TOP + .9)
axR.set_xlabel("run time, as multiples of enuf (= 1), log scale",
               fontsize=9)
axR.set_title("run time: bars = × enuf;\nnumbers = secs per data set",
              fontsize=9)
axR.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
out = sys.argv[1] if len(sys.argv) > 1 else f"{HERE}/fig6_bands"
fig.savefig(out + ".png", dpi=160)
fig.savefig(out + ".pdf")
print("wrote", out, "| ranks:", {p: R[p] for p in order})
