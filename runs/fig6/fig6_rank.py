#!/usr/bin/env python3
# fig6, banded like fig5's middle panel: one dot (mean win gain +-
# sd/sqrt(n)) per planner, sorted; dotted lines between rank bands.
# Ranks come from enuf.rank (cliffs delta + ks, the paper's test),
# fed each planner's 60 per-set mean gains. usage: fig6_rank.py out
import glob, os, sys
from math import sqrt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import enuf                                  # the freshly synced package

HERE = os.path.dirname(os.path.abspath(__file__))
EXCLUDE = {"alves"}
G, T = {}, {}                                # per-planner gains, secs
for f in glob.glob(f"{HERE}/fig6_*.txt"):
  for ln in open(f):
    ws = ln.split()
    if len(ws) < 3: continue
    for cell in ws[2:]:
      p, g, k, d, t = cell.split(":")
      if p in EXCLUDE: continue
      G.setdefault(p, []).append(float(g))
      T.setdefault(p, []).append(float(t))

# enuf.rank: 1 = lowest median; negate so rank 1 = highest gain
R = enuf.rank({p: [-g for g in gs] for p, gs in G.items()})
order = sorted(G, key=lambda p: (R[p], -sum(G[p]) / len(G[p])))
bands = max(R.values())
colors = plt.cm.RdYlGn_r([ (R[p]-1) / max(1, bands-1) for p in order ])

fig, ax = plt.subplots(figsize=(7, 4.2))
ys = range(len(order), 0, -1)
for y, p, c in zip(ys, order, colors):
  gs = G[p]; mu = sum(gs) / len(gs)
  se = (sum((g - mu) ** 2 for g in gs) / (len(gs) - 1)) ** .5
  ax.errorbar(mu, y, xerr=se, fmt="o", ms=6, color="dimgray",
              mfc=c, mec="dimgray", capsize=2, lw=1)
  ax.annotate(f"{mu:.2f}", (mu + se + .012, y), va="center", fontsize=9)
  secs = sum(T[p]) / len(T[p])
  ax.annotate(f"{secs:,.1f}s" if secs >= .05 else "",
              (.78, y), va="center", fontsize=8, color="gray")
# dotted separators and rank labels, between bands
prev = None
for y, p in zip(ys, order):
  if prev is not None and R[p] != prev:
    ax.axhline(y + .5, color="gray", lw=.7, ls=":")
  if R[p] != prev:
    ax.annotate(f"rank={R[p]}", (.98, y), va="center", ha="right",
                fontsize=9, color="gray")
  prev = R[p]
ax.set_yticks(list(ys)); ax.set_yticklabels(order)
ax.set_xlim(-.02, 1.02)
ax.set_xlabel("mean win gain ± sd over 60 data sets\n"
              "(0 = no gain; 1 = avg row → best row);"
              " gray: secs per data set")
ax.set_title("60 sets, ranked (green best → red worst)", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = sys.argv[1] if len(sys.argv) > 1 else f"{HERE}/fig6_rank"
fig.savefig(out + ".png", dpi=160)
fig.savefig(out + ".pdf")
print("ranks:", {p: R[p] for p in order})
