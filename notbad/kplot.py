import sys
# vim: set ts=2 sw=2 sts=2 et :
# usage: python3 kplot.py ../runs/stop/stop62.txt notbad_kmax -0.10724,1.00684
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
# usage: kplot.py stop62.txt out -- Fig 5's sets, order and y scale; win
# after at most k = 1, 2, 3, 4 changes (never more than |x|)
R = []
for l in open(sys.argv[1]):
  w = l.split()
  if len(w) < 3 or ":" not in w[2]: continue
  d = {k: float(v) for k, v in (x.split(":") for x in w[2:])}
  R.append((w[0], int(w[1]), d))
R.sort(key=lambda r: r[2]["k48"] - r[2]["before"])   # Fig 5's order
BEFORE, LINE, GRID = "#b4bcc6", "#d0d7de", "#eaeef2"
KC = {1: "#e69f00", 2: "#d55e00", 3: "#8e44ad", 4: "#0b3c78"}
MK = {1: "v", 2: "s", 3: "^", 4: "o"}
fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.6, 3.4), gridspec_kw=dict(width_ratios=[5.2, 1.3]))
xs = range(len(R))                     # one line per series, across sets
ax.plot(xs, [d["before"] for _, _, d in R], "--", color="#8c959f", lw=1.2,
        label="before")
for k, c in KC.items():
  ax.plot(xs, [d[f"k{k}"] for _, _, d in R], "-", marker=MK[k], color=c,
          lw=2.2 if k == 3 else .8, ms=4 if k == 3 else 2.5,
          alpha=1 if k == 3 else .75, label=f"k ≤ {k}",
          zorder=10 if k == 3 else 2 + k)
ax.plot(xs, [d["k48"] for _, _, d in R], "-", marker="D", color="#000000",
        lw=1.6, ms=3, label="4 or 8 (default)", zorder=1.5)
ax.axhline(0, color="#8c959f", lw=.8)
ax.legend(fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=6, handlelength=2.2, columnspacing=1.2)
ax.set_xticks([])
ax.set_xlabel(f"{len(R)} data sets, in Fig. 5's order (its gain, after minus before)", fontsize=9)
ax.set_ylabel("mean win\n(0 = average row, 1 = best)", fontsize=9)
ax.set_ylim(*map(float, sys.argv[3].split(","))) if len(sys.argv) > 3 else None
ax.tick_params(labelsize=8); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
area = lambda s: sum(d[s] - d["before"] for _, _, d in R)
bars = [(f"k ≤ {k}", area(f"k{k}"), KC[k]) for k in KC] + [("4 or 8", area("k48"), "#000000")]
top = bars[-1][1]
for i, (lab, a, c) in enumerate(bars):
  y = len(bars) - 1 - i
  bx.barh(y, a, color=c, height=.62, alpha=1 if lab in ("k ≤ 3", "4 or 8") else .75)
  bx.text(a + top * .03, y, f"{100 * a / top:.0f}%", va="center", fontsize=8)
bx.set_yticks(range(len(bars)), [b[0] for b in bars][::-1], fontsize=8)
bx.set_xlim(0, top * 1.35); bx.tick_params(labelsize=8, length=0)
bx.set_xlabel("gain area: Σ over sets\nof (after − before)", fontsize=9)
bx.set_title("% of 4-or-8's area", fontsize=9, loc="left")
for sp in ("top", "right", "left"): bx.spines[sp].set_visible(False)
bx.grid(axis="x", color=GRID); bx.set_axisbelow(True)
fig.tight_layout(); fig.savefig(sys.argv[2] + ".pdf"); fig.savefig(sys.argv[2] + ".png", dpi=200)
