#!/usr/bin/env python3
# enuf's k-sweep, in the layout of the paper's Fig. 8 (notbad_kmax).
# Left: one line per k, over the 60 sets, sorted by the biggest k's
# gain. Right: gain area (the sum over sets) as a share of the best
# k's area. usage: ksweep_plot.py in.txt out
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1] if len(sys.argv) > 1 else "ksweep1.txt"
out = sys.argv[2] if len(sys.argv) > 2 else "ksweep"
HERE = os.path.dirname(os.path.abspath(__file__))
if not os.path.isabs(src): src = f"{HERE}/{src}"

G = {}                                   # {k: {set: gain}}
for ln in open(src):
  ws = ln.split()
  if len(ws) < 3: continue
  for c in ws[2:]:
    p, g, *_ = c.split(":")
    G.setdefault(int(p[4:]), {})[ws[0]] = float(g)

ks = sorted(G)
ref = 4 if 4 in ks else max(ks)        # sort and compare against k=4
order = sorted(G[ref], key=lambda s: G[ref][s])
COL = {2: "#e8a33d", 4: "#7b4ea3", 6: "#3f7cc0", 8: "#222222"}

fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 3.6),
                               width_ratios=[2.6, 1])
for k in ks:
  ys = [G[k][s] for s in order]
  axL.plot(range(len(order)), ys, marker="o", ms=3, lw=1.4,
           color=COL.get(k, "gray"), label=f"k $\\leq$ {k}",
           zorder=9 if k == ref else 3)
axL.axhline(0, color="gray", lw=.6)
axL.set_xlabel(f"{len(order)} data sets, sorted by k$\\leq${ref}'s win gain")
axL.set_ylabel("mean win gain\n(0 = no gain, 1 = avg row → best)")
axL.legend(fontsize=8, ncol=len(ks), loc="upper left", frameon=False)
axL.spines[["top", "right"]].set_visible(False)

area = {k: sum(G[k].values()) for k in ks}
big  = max(ks, key=lambda k: area[k])      # the fullest rule: the 100%
top  = area[big]
ys = range(len(ks), 0, -1)
for y, k in zip(ys, ks):
  axR.barh(y, 100 * area[k] / top, height=.6, color=COL.get(k, "gray"))
  axR.annotate(f"{100 * area[k] / top:.0f}%",
               (100 * area[k] / top + 1.5, y), va="center", fontsize=9)
axR.set_yticks(list(ys))
axR.set_yticklabels([f"k $\\leq$ {k}" for k in ks], fontsize=10)
axR.set_xlim(0, 118)
axR.set_xlabel("gain area: Σ over sets of the win gain,\n"
               f"as a share of k$\\leq${big}'s area")
axR.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
if not os.path.isabs(out): out = f"{HERE}/{out}"
fig.savefig(out + ".png", dpi=160); fig.savefig(out + ".pdf")
print("wrote", out, "| areas:",
      {k: f"{100 * area[k] / top:.0f}%" for k in ks})
