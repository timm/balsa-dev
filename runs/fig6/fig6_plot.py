#!/usr/bin/env python3
# fig6: per-set win gain, one line per planner, sets sorted by the
# enuf column. Reads every fig6_*.txt in this dir; a planner absent
# from a set is just missing from its line. usage: fig6_plot.py out
import glob, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
EXCLUDE = {"alves"}
COLS = {}                      # {set: {planner: (gain, changes, secs)}}
for f in glob.glob(f"{HERE}/fig6_*.txt"):
  for ln in open(f):
    ws = ln.split()
    if len(ws) < 3: continue
    name = ws[0]
    for cell in ws[2:]:
      p, g, k, d, t = cell.split(":")
      if p in EXCLUDE: continue
      COLS.setdefault(name, {})[p] = (float(g), float(k), float(t))

order = sorted(COLS, key=lambda n: COLS[n].get("enuf", (-9,))[0])
planners = sorted({p for d in COLS.values() for p in d},
                  key=lambda p: -sum(d[p][0] for d in COLS.values()
                                     if p in d) /
                                 max(1, sum(p in d for d in COLS.values())))
STYLE = {"enuf":   dict(color="#1a7a3a", lw=2.2, zorder=9),
         "tabicl": dict(color="#222222", lw=1.4),
         "random": dict(color="#bbbbbb", lw=1.4),
         "alves":  dict(color="#4477cc", lw=1.4),
         "xtree":  dict(color="#cc7722", lw=1.4),
         "sa":     dict(color="#aa44aa", lw=1.4),
         "nsga3":  dict(color="#8899aa", lw=1.4),
         "dice":   dict(color="#cc4444", lw=1.4),
         "revise": dict(color="#88aa44", lw=1.4),
         "lgbm":   dict(color="#2a6fdb", lw=1.4)}

fig, ax = plt.subplots(figsize=(10, 4.2))
for p in planners:
  xs = [i for i, n in enumerate(order) if p in COLS[n]]
  ys = [COLS[order[i]][p][0] for i in xs]
  gs = [COLS[n][p][0] for n in order if p in COLS[n]]
  ts = [COLS[n][p][2] for n in order if p in COLS[n]]
  lab = (f"{p}  ({sum(gs)/len(gs):.2f} gain, "
         f"{sum(ts)/len(ts):.1f}s/set, n={len(gs)})")
  ax.plot(xs, ys, marker="o", ms=2.5, label=lab,
          **STYLE.get(p, dict(lw=1.2)))
ax.axhline(0, color="gray", lw=.6)
ax.set_xlabel(f"{len(order)} data sets, sorted by enuf's win gain")
ax.set_ylabel("mean win gain\n(0 = no help, 1 = average row to best)")
ax.legend(fontsize=8, loc="upper left", framealpha=.95)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = sys.argv[1] if len(sys.argv) > 1 else f"{HERE}/fig6_draft"
fig.savefig(out + ".png", dpi=160)
fig.savefig(out + ".pdf")
print("wrote", out + ".png/.pdf", "| planners:", ", ".join(planners))
