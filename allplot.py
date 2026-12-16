#!/usr/bin/env python3 -B
"""allplot: the whole corpus on one axis, in one group.

Figures 2-5 split their sets into panels -- numeric, symbolic, mixed,
large, issues, smells, defects, static, config, process, systems -- which
is four crowded figures to read before the headline arrives.  This draws
the same numbers with the panels taken out: every data set on one axis,
ordered by LightGBM, so the shape of the comparison is one glance.

Per-set names are dropped with the panels.  A hundred rotated labels at
this width are unreadable anyway, and the point of this figure is the
shape of the four curves, not which set sits at x=57.  Figures 2-5 keep
the names for anyone who wants them.

Two modes, because the two corpora are scored differently:

  cls   AUC, 0..100, higher is better.  Reads the %folds lines of the
        run tables written by tabicl3.py.
  reg   rel = MAE/MAE(predict the mean), where SMALL is good, so the
        axis is inverted and higher still means better.  Reads the csvs
        written by reg2csv.py.
  abl   the acquisition ablation: smart acquire against random select,
        with the ranker held fixed at 1nn and the same budget.  The one
        comparison that asks whether the "active" in active learning is
        doing any work.
  act   active learning: the win score of the row the optimizer chose,
        where 100 is the best row in the table.  Higher is better.
        Reads the %folds and %secs lines of runs/active*.txt.

usage: allplot.py cls OUT.png runs/nose39-yue.txt runs/se61-yue.txt
       allplot.py reg OUT.png runs/reg56.csv runs/sereg.csv
       allplot.py act OUT.png runs/active*.txt
"""
import csv, os, sys, statistics as st
import re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# label, colour, marker -- the same ink as every other figure here
INK = {"tree":  ("#2ca02c", "^"), "lgbm(100)": ("#2a6fdb", "o"),
       "balsa(30)": ("#e8613c", "s"), "TabICL":    ("#000000", "D"),
       "random":    ("#8a8f98", "v"), "1nn": ("#7b3fa0", "P"),
       "acquire+1nn": ("#e8613c", "s"), "random+1nn": ("#8a8f98", "v"),
       "acq:tree":   ("#2ca02c", "^"), "acq:lgbm(100)": ("#2a6fdb", "o"),
       "acq:balsa(30)":  ("#e8613c", "s"), "acq:1nn":       ("#7b3fa0", "P"),
       "acq:TabICL":    ("#000000", "D"), "rand:1nn":      ("#17a9b8", "v"),
       "1nn(30)":  ("#7b3fa0", "P"), "1nn(1)": ("#c48ad6", "x")}
ORDER = ["tree", "lgbm(100)", "balsa(30)", "TabICL"]
# 1nn(30): thirty 1nn voters, each with its own columns, rows and
# index (fmap.py). balsa(30) is recorded but no longer drawn here:
# lgbm(100) stands as the tree ensemble.
REGORDER = ["tree", "1nn(1)", "1nn(30)", "lgbm(100)", "TabICL"]
CLSORDER = ["tree", "1nn(1)", "1nn(30)", "lgbm(100)", "TabICL"]
# `random` -- the same budget spent with no model -- is the floor these
# are judged against, and sec:active reports it; it is kept out of the
# figure, where six lines were two too many to follow.
# the optimizer study names its treatments by how the 45 training rows
# were chosen as well as by what ranked the test set, because the first
# half of that pair turns out to matter less than anyone expects
ACTORDER = ["tree", "lgbm(100)", "1nn", "TabICL"]
ABLORDER = ["random+1nn", "acquire+1nn"]
FS = dict(tick=14, lab=15, mono=13, bar=15)


def spread(v):
    "The sd the other figures draw: a robust (p90-p10)/2.56 over folds."
    v = sorted(v); n = len(v)
    q = lambda p: v[min(n - 1, int(p * n))]
    return (q(.9) - q(.1)) / 2.56


def read_cls(paths):
    "set -> treatment -> folds, plus total seconds per treatment."
    key = {"1:q16": "tree", "n30": "balsa(30)",
           "lgbm": "lgbm(100)", "tabicl": "TabICL", "fmap30": "1nn(30)",
           "fmap1all": "1nn(1)"}
    F, secs = {}, dict.fromkeys(CLSORDER, 0.0)
    for p in paths:
        L = open(p).read().splitlines()
        head = [key.get(h, h) for h in L[0].split()[1:]]
        for line in L:
            if line.startswith("%folds"):
                _, f, t, *v = line.split()
                F.setdefault(f, {})[key.get(t, t)] = [float(x) for x in v]
            elif line.startswith("#secs"):
                for h, x in zip(head, line.split()[3:]):
                    if h in secs: secs[h] += float(x)
    return F, secs


def read_act(paths, abl=False):
    """The acquire-only arms of the active-learning run.  Its tables carry
    their own per-fold seconds, so the runtime bars here are measured on
    exactly the folds the curves are drawn from."""
    key = ({"a.knn": "acquire+1nn", "r.knn": "random+1nn"} if abl else
           {"a.b1": "tree", "a.lgbm": "lgbm(100)",
            "a.tabicl": "TabICL", "a.knn": "1nn"})
    F, secs = {}, dict.fromkeys(ABLORDER if abl else ACTORDER, 0.0)
    for p in paths:
        for l in open(p):
            if l.startswith("%folds"):
                _, s_, a, *v = l.split()
                if a in key: F.setdefault(s_, {})[key[a]] = [float(x) for x in v]
            elif l.startswith("%secs"):
                _, s_, a, *v = l.split()
                if key.get(a) in secs: secs[key[a]] += sum(float(x) for x in v)
    return F, secs


def read_reg(paths):
    key = {"tree1": "tree", "tree30": "balsa(30)",
           "tree(1)": "tree", "tree(30)": "balsa(30)",
           "lgbm": "lgbm(100)", "tabicl": "TabICL",
           "fmap30": "1nn(30)", "fmap1all": "1nn(1)"}
    F, secs = {}, dict.fromkeys(REGORDER, 0.0)
    for p in paths:
        for r in csv.DictReader(open(p)):
            for a, nm in key.items():
                v = r.get(f"rel_{a}", "")
                if v != "":           # gain: percent of the lazy error removed
                    F.setdefault(r["data"], {}).setdefault(nm, []).append(
                        100 * (1 - float(v)))
        stem = p.rsplit(".", 1)[0]
        if os.path.exists(stem + ".txt"):
            head = [key.get(h, h) for h in open(stem + ".txt").readline().split()[1:]]
            for line in open(stem + ".txt"):
                if line.startswith("#secs"):
                    for h, x in zip(head, line.split()[3:]):
                        if h in secs: secs[h] += float(x)
        if os.path.exists(stem + "-tabicl.txt"):
            for line in open(stem + "-tabicl.txt"):
                if line.startswith("#secs"):
                    secs["TabICL"] += float(line.split()[-1])
    return F, secs


# The optimization sets name their corpus directory instead of carrying
# an "se/" prefix: configurable systems, configuration spaces and process
# models are SE; sales, health, financial, behaviour, RL and the synthetic
# test sets are not.
SEDIRS = ("config/", "systems/", "process/", "binary_config/", "se/")


def se_sets(paths):
    """Which data sets came from the SE corpus.  Classification names
    carry an "se/" prefix; regression names do not, so those are known
    only by the file they were read from (sereg*, se61*); optimization
    names are known by their corpus directory (SEDIRS)."""
    out = set()
    for p in paths:
        if not os.path.basename(p).startswith("se"): continue
        if p.endswith(".csv"):
            out |= {r["data"] for r in csv.DictReader(open(p))}
        else:
            out |= {l.split()[1] for l in open(p) if l.startswith("%folds")}
    return out


def main():
    mode, out, paths = sys.argv[1], sys.argv[2], sys.argv[3:]
    if mode == "abl":
        F, secs = read_act(paths, abl=True)
    else:
        F, secs = {"cls": read_cls, "reg": read_reg,
                   "act": read_act}[mode](paths)
    global ORDER, VARARMS
    if mode == "cls":
        ORDER = [a for a in CLSORDER if secs.get(a)]
    elif mode == "reg":
        ORDER = [a for a in REGORDER if secs.get(a)]
    elif mode == "abl":
        ORDER = ABLORDER
        VARARMS = tuple(ABLORDER)
    elif mode == "act":
        ORDER = ACTORDER
        # `random` is the budget spent without a model: it is the baseline
        # the others are judged against, not a learner being compared
        VARARMS = ("tree", "1nn", "lgbm(100)", "TabICL")
    nan = float("nan")
    mu = {(s, a): (st.fmean(F[s][a]) if a in F[s] else nan)
          for s in F for a in ORDER}
    sd = {(s, a): (spread(F[s][a]) if a in F[s] else nan)
          for s in F for a in ORDER}
    # One treatment sets the order, so its curve is monotone and the
    # others are read against it.  If that treatment missed a set (TabICL
    # is capped by rows in regression), those sets sort last, among
    # themselves by the fallback -- a NaN key would order nothing.
    SORT = os.getenv("SORTBY", "acquire+1nn" if mode == "abl" else
                     "1nn" if mode == "act" else "1nn(30)")
    FALL = "lgbm(100)"
    hi = True                              # every panel: large is good
    def key(s):
        v = mu[(s, SORT)]
        if v == v: return (0, -v if hi else v)
        w = mu[(s, FALL)]
        return (1, -w if hi else w)
    sets = sorted(F, key=key)
    # SPLITSE: one panel, two blocks.  The cost box and the key still
    # speak for the whole corpus; only the curves are cut in two, so
    # SE and non-SE behaviour can be read against one legend.
    SPLIT = None
    _se = se_sets(paths) | {s_ for s_ in F
                            if s_.startswith(SEDIRS)}
    if os.getenv("SPLITSE") and _se and len(_se) < len(F):
        left  = [s_ for s_ in sets if s_ not in _se]
        right = [s_ for s_ in sets if s_ in _se]
        sets, SPLIT = left + right, len(left)
    # a gap in x, and the curves drawn per block, so no line crosses the
    # divide.  Joining them drew a cliff that is an artefact of the sort,
    # not a result.
    GAPW = max(4.0, len(sets) * .055)
    xs = np.arange(len(sets), dtype=float)
    if SPLIT: xs[SPLIT:] += GAPW

    # Panel heights differ on purpose.  2a's curves are smooth and
    # bunched at the top, so they say what they say in half the room;
    # 2c's cross constantly and need all of it.  The three still sum to
    # what one height times three would have been.
    # The sd gets its own bar panel under the curves, on the SAME scale:
    # ten points of sd stand as tall on the page as ten points of mean.
    # So the two panels' heights are in the ratio of their y ranges.
    LO, HI = (0, 100) if mode in ("cls", "act", "abl") else (-45, 100)
    sdmax = max(v for v in sd.values() if v == v)
    SDHI = 10 * int(sdmax / 10 + 1)
    R, S = HI - LO, SDHI
    HGT = {"cls": 3.3, "reg": 3.3, "act": 3.3}.get(mode, 3.5)
    HGT *= (R + S) / R
    # the key's heading once hung past its right edge; now it does not,
    # and the width it held goes to white space either side of the
    # curves.  The figure widens with the gaps, so every panel keeps
    # its size on paper.
    GAP1, GAP2, VW = 4.0, 1.2, 9.76
    # BW: the cost panel is a tall rectangle, not a square.  Narrowing
    # it hands 2.7 units of width to the curves, which is where the
    # reading happens.  Area-proportionality survives because the
    # nested sides below are scaled by BW too.
    BW = 1.0
    fig = plt.figure(figsize=(14.3 * (32.8 + GAP1 + GAP2) / 37.1, HGT))
    gs = fig.add_gridspec(1, 5, wspace=0,
                          width_ratios=[7.2, GAP1, 20.24, GAP2, VW])
    bx, ax = fig.add_subplot(gs[0]), fig.add_subplot(gs[2])
    vx = fig.add_subplot(gs[4])
    # made outside the gridspec (tight_layout cannot place it), then
    # cut from the bottom of the curves' cell once the layout settles
    sx = fig.add_axes([0, 0, 1, 1], sharex=ax)
    sx.set_in_layout(False)

    bw = .8 / len(ORDER)
    for k, a in enumerate(ORDER):
        c, m = INK[a]
        ms = 3.4 if len(sets) < 80 else 2.4
        for lo, hi in (((0, SPLIT), (SPLIT, len(sets))) if SPLIT
                       else ((0, len(sets)),)):
            ax.plot(xs[lo:hi], [mu[(s, a)] for s in sets[lo:hi]],
                    color=c, marker=m, lw=1.8, ms=ms)
        sx.bar(xs - .4 + bw * (k + .5), [sd[(s, a)] for s in sets],
               width=bw, color=c, lw=0)

    _st = 10 if SDHI <= 30 else 20
    sx.set_ylim(0, SDHI); sx.set_yticks(range(_st, SDHI + 1, _st))
    sx.invert_yaxis()                  # hangs down from the curves
    sx.set_ylabel("sd", fontsize=FS["lab"])
    sx.tick_params(axis="y", labelsize=FS["tick"])
    sx.grid(axis="y", color="#ddd"); sx.set_axisbelow(True)
    sx.set_facecolor("#fcfcfa")
    for s_ in ("bottom", "right"): sx.spines[s_].set_visible(False)
    if mode in ("cls", "act", "abl"):
        # 50..100: no data set's mean falls below 50 (lowest is 50.4), so
        # nothing is clipped and the curves get twice the vertical room
        lo = 50 if mode == "cls" else 0
        ax.set_ylim(lo, 100); ax.set_yticks(range(lo, 101, 10 if lo else 20))
        ax.set_yticks(range(lo + 5, 100, 10) if lo else range(10, 100, 20),
                      minor=True)
        # 2b's label already defines err, so 2c's should define win
        ax.set_ylabel("AUC" if mode == "cls" else
                      r"win = 100($\mu$-y) / ($\mu$-min)",
                      fontsize=FS["lab"])
    else:
        ax.set_ylim(-45, 100)                 # below 0: worse than the mean
        ax.set_yticks(range(-40, 101, 20))
        ax.set_yticks(range(-30, 100, 20), minor=True)
        ax.axhline(0, color="#999", lw=1.4, ls=(0, (6, 4)))
        ax.set_ylabel("gain =\n100(1 - MAE/MAE(mean))", fontsize=FS["lab"])
    ax.tick_params(axis="y", which="minor", length=0)
    ax.grid(axis="y", which="major", color="#ddd")
    ax.grid(axis="y", which="minor", color="#b0b0b0", ls=(0, (4, 4)), lw=1)
    ax.tick_params(axis="y", labelsize=FS["tick"])
    ax.set_xlim(-1, len(sets))
    ax.set_xticks([])
    sx.tick_params(axis="x", length=0)
    miss = sum(1 for s in sets if mu[(s, SORT)] != mu[(s, SORT)])
    TASK = {"cls": "classification", "reg": "regression"}.get(mode,
                                                              "optimization")
    if SPLIT:
        _mid = (xs[SPLIT - 1] + xs[SPLIT]) / 2
        for _a in (ax, sx):
            _a.axvline(_mid, color="#333", lw=1.1, ls=(0, (4, 3)),
                       zorder=5)
        _yl = ax.get_ylim()[1]
        for _x, _n, _t in ((xs[:SPLIT].mean(), SPLIT, "non-SE"),
                           (xs[SPLIT:].mean(), len(sets) - SPLIT, "SE")):
            ax.text(_x, _yl, f"{_t} ({_n})", ha="center", va="bottom",
                    fontsize=FS["lab"] - 1, weight="bold", color="#333")
    sx.set_xlabel(f"{len(sets)} {TASK} data sets, ordered by {SORT}'s mean"
                  + (", within each block" if SPLIT else "")
                  + (f" ({miss} it did not run come last)" if miss else ""),
                  fontsize=FS["lab"])
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)

    # COST as nested area-proportional squares, the same ink as the
    # old Fig 1: the big black box is the dearest treatment; every
    # other algorithm in the row nests in its bottom-left corner at
    # side = sqrt(its secs / the dearest's).  At this scale the cheap
    # ones are specks, which is the panel's point.
    bt = sorted(((secs[a], a, INK[a][0]) for a in ORDER if secs.get(a)),
                reverse=True)
    big, bign, bigc = bt[0]
    bx.set_aspect("equal", adjustable="box")
    bx.set_xlim(0, BW * 1.02); bx.set_ylim(0, 1.02)
    bx.add_patch(plt.Rectangle((0, 0), BW, 1, fc=bigc, ec=bigc))
    short = lambda n: n[4:] if n.startswith("acq:") else n
    bx.text(.96, .96, f"{short(bign)}\n{big:,.0f}s", ha="right", va="top",
            color="white", weight="bold", fontsize=FS["bar"] - 1,
            linespacing=1.15)
    y0 = .74 if len(bt) > 4 else .72    # four labels start lower, so
    # the TabICL name stands alone in the top-right
    label_step = (.27 if mode == "act" else .17) * BW
    dx = 0.05 * BW                      # inset from the big square's
    for k, (c_, a, col) in enumerate(bt[1:]):   # edges, so the specks
        r = (c_ / big * BW) ** .5               # stand clear of them
        bx.add_patch(plt.Rectangle((dx, .05), r, r, fc=col,
                                   ec="white", lw=.6))
        # labels stack top-left; every arrow leaves the label's LEFT
        # edge (relpos), so no arrow ever crosses the text column
        # a trailing "(100)" goes on its own line: the box is narrow
        _nm = a if BW > .8 else re.sub(r"(\(\d+\))$", r"\n\1", a)
        bx.annotate(f"{_nm}\n{c_:,.0f}s", xy=(dx + r * .5, r + .05),
                    xytext=(dx + r * .5 if k == 0 else .06 * BW + label_step * k,
                            y0 - .20 * k), color="white",
                    fontsize=FS["bar"] - (4.5 if mode == "act" else 2.5),
                    va="center", weight="bold",
                    linespacing=1.05,
                    arrowprops=dict(arrowstyle="->", color="white",
                                    lw=.6, shrinkA=4, shrinkB=5,
                                    relpos=(0, .5)))
        dx += r + .04 * BW
    bx.set_xticks([]); bx.set_yticks([])
    HEADS = [(bx, "COST", "(seconds)", .5, "center")]
    bx.set_facecolor("#fcfcfa")
    for s_ in bx.spines.values(): s_.set_visible(False)

    # right: the whole key, so nothing sits on top of the curves.
    # name, its solid line and mean, its dashed sd line, and what the
    # step up to it costs.  NO marks a treatment nothing would buy:
    # something else already scores as well in no more time.
    #
    # A "point" here is the table's point, not the raw unit: for reg the
    # score is a ratio, and one point is 0.01 of it.  Without the x100
    # this panel priced a whole unit of rel and read 100 times the table.
    PT = 1
    # averaged over the sets EVERY treatment ran, not over each one's own
    # set list.  TabICL is capped by rows, so scoring it on 69 sets and
    # the rest on 79 made this panel disagree with Table 7 by a third.
    common = [s_ for s_ in sets
              if all(mu[(s_, a)] == mu[(s_, a)] for a in ORDER)]
    tv = [(a, st.fmean([mu[(s_, a)] for s_ in common]),
           st.fmean([sd[(s_, a)] for s_ in common]), secs.get(a, 0))
          for a in ORDER if secs.get(a)]
    tv.sort(key=lambda r: r[1])
    # rank: the rig's own test (tree_eg.rank: Cliff's delta and KS must
    # BOTH see a difference) run over the per-set means the mean column
    # averages.  1 is best; treatments it cannot tell apart share a rank.
    from tree_eg import rank as _rank
    _sgn = 1
    _r = _rank({a: [_sgn * mu[(s_, a)] for s_ in common]
                for a, *_ in tv})
    RK = {a: max(_r.values()) - r + 1 for a, r in _r.items()}
    DP = 0
    # a wider y range with the rows unchanged pulls them together:
    # the text is fixed in points, the axis is not
    # column stops follow the longest name: "acq:lgbm(100)" is half
    # again as wide as "lgbm(100)" and ran straight into its own swatch
    NW = 3.3 * max(len(n) for n, *_ in tv)
    X1, XR = NW + 7, NW + 30          # solid swatch, and the rank
    X2 = XR + 22                       # the mean
    X3, X4 = X2 + 20, X2 + 62          # mean sd, and secs/unit
    # One row spacing for all three panels, in INCHES.  A fixed span in
    # axis units was right while every panel was the same height; now
    # they are not, and a tall panel stretched its rows apart.  Scaling
    # the span with the height keeps the gap constant on paper.
    SPAN, TOP = 9.05 * HGT / 3.5, len(tv) + 2.05
    XHI, XLO = X4 + 1.5, 0
    vx.set_xlim(XLO, XHI); vx.set_ylim(TOP - SPAN, TOP)
    vx.set_xticks([]); vx.set_yticks([])
    mono2 = dict(family="monospace", fontsize=FS["mono"] - 1)
    hd = dict(family="monospace", fontsize=FS["mono"] - 3, color="#555")
    UNIT = {"cls": "AUC", "reg": "gain"}.get(mode, "win")
    header_y = len(tv) - .55          # headings sit on one baseline;
    hb = dict(ha="right", va="bottom", **hd)   # two-line ones grow up
    vx.text(X2, header_y, f"mean\n{UNIT}", **hb)
    vx.text(XR, header_y, "rank", **hb)
    vx.text(X3, header_y, "mean\nsd", **hb)
    vx.text(X4, header_y, "$\\Delta$secs", **hb)
    # every row priced the same way: its total seconds over the points it
    # Each row is priced against the row ABOVE it: the extra seconds it
    # costs over the best cheaper alternative, divided by the extra
    # points that buys.  Pricing everything against the worst treatment
    # instead would measure TabICL against a single tree this paper
    # itself calls crippled -- flattering arithmetic, but a baseline a
    # reviewer is right to distrust.  Nobody chooses between the best
    # method and the worst one; they choose against the best cheap one.
    #
    # A step can go negative, when a row is better AND cheaper than the
    # one above it.  Those read "free", which is the stronger fact.
    prev, price_box = None, None
    for k, (n, v, sv, c) in enumerate(tv):
        y = len(tv) - 1 - k
        if prev is None:
            cell = "baseline"
        else:
            d = (v - prev[0]) * PT
            dc = c - prev[1]
            cell = f"{dc:+,.0f}"         # raw extra seconds, signed
        prev = (v, c)
        col, mk = INK[n]
        vx.text(NW, y, n, ha="right", va="center", color=col, **mono2)
        vx.plot([X1, X1 + 10], [y, y], color=col, lw=2.0)
        vx.plot(X1 + 5, y, mk, color=col, ms=5)
        vx.text(X2, y, f"{v:.{DP}f}", ha="right", va="center", **mono2)
        vx.text(XR, y, str(RK[n]), ha="right", va="center", **mono2)
        vx.text(X3, y, f"{sv:.{DP}f}", ha="right", va="center", **mono2)
        _c = vx.text(X4, y, cell, ha="right", va="center", **mono2)
        if n.endswith("TabICL"):            # the one being pointed at
            _c.set_bbox(dict(boxstyle="round,pad=.28", fc="none",
                             ec="#b03020", lw=1.0))
            price_box = _c.get_bbox_patch()
    HEADS.append((vx, "VALUE (COST per BENEFIT)",
                  "extra seconds over the row above:\n"
                  "(smaller is better)",
                  (X4 - XLO) / (XHI - XLO), "right"))
    # the two annotations the argument rests on, in the space under the
    # key: what we suggest, and what the alternative costs
    _ann = dict(fontsize=FS["mono"] - 1, family="monospace",
                annotation_clip=False)
    # Keep the callout in the layout pass and align it after layout settles.
    valuable = None
    if price_box is not None:
        fig.canvas.draw()
        valuable = vx.annotate(
                "valuable ?", xy=(1, 0), xycoords=price_box,
                xytext=(-8, -62), textcoords="offset points",
                ha="right", va="center",
                color="white", weight="bold",
                family="monospace", fontsize=FS["mono"] + 4,
                annotation_clip=False,
                bbox=dict(boxstyle="round,pad=.42", fc="#b03020",
                          ec="none"))
    vx.set_facecolor("#fcfcfa")
    for s_ in vx.spines.values(): s_.set_visible(False)

    fig.set_facecolor("#fcfcfa"); ax.set_facecolor("#fcfcfa")
    plt.tight_layout()
    # the square at ONE physical size in every figure: aspect="equal"
    # alone let each figure's own layout pick a different side length
    _p = bx.get_position()
    _w, _h = 2.5 / fig.get_figwidth(), 2.5 / fig.get_figheight()
    bx.set_position([_p.x0, _p.y1 - _h, _w, _h])
    # park the y label against its own axis, clear of the runtime bars
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    w    = ax.yaxis.label.get_window_extent(rend).width
    bars = bx.get_tightbbox(rend).x1
    tick = min(t.get_window_extent(rend).x0 for t in ax.get_yticklabels())
    _lx = ax.transAxes.inverted().transform(
        (max(bars + 8 + w / 2, tick + 7 - w / 2), 0))[0]
    ax.yaxis.set_label_coords(_lx, .5)
    sx.yaxis.set_label_coords(_lx, .5)
    fig.canvas.draw()
    # Row spacing from the axes' REAL height, not the figure's: the
    # column headings take a slice off the top, so a span computed from
    # figure inches packed the rows tighter than intended and they
    # collided.  0.23in per row, measured after the layout settles.
    # ... but never smaller than the rows themselves: a short panel once
    # produced a span under len(tv), which put the lower rows outside the
    # axis.  Text is not clipped by default and lines are, so the names
    # stayed and their swatches vanished -- a confusing way to fail.
    # The curve panel shares a gridspec row with the runtime bars, whose
    # rotated names hang well below their axes -- so the whole row was
    # shrunk to clear text that belongs to a different panel.  Drop the
    # curves' floor to just above their OWN x label instead.  The three
    # panels no longer share a baseline, which is a cost worth paying.
    # The curves and the sd bars split what is left in the ratio of
    # their y ranges, so one point is one height in both.
    _p = ax.get_position()
    _lab = fig.transFigure.inverted().transform(
        (0, sx.xaxis.label.get_window_extent(rend).height))[1]
    _y0, _gap = _p.y0 + _lab + .035, .012
    # headroom: the block names sit on the panel's top edge, so when the
    # curves are split the whole stack drops a little to let them breathe
    _head = .055 if SPLIT else 0
    _tot = _p.y1 - _y0 - _gap - _head
    _ah = _tot * R / (R + S)
    ax.set_position([_p.x0, _p.y1 - _head - _ah, _p.width, _ah])
    sx.set_position([_p.x0, _y0, _p.width, _tot - _ah])

    # headings in FIGURE coordinates, on one baseline: as axes-relative
    # text they sat at three different heights and each reserved space
    # above its own plot
    BEN = {"cls": ("BENEFIT (for classification)",
                   "AUC (higher on the page is better)"),
           "reg": ("BENEFIT (for regression)",
                   "gain (higher on the page is better)")}.get(
               mode, ("BENEFIT (for optimization)",
                      "win (higher on the page is better)"))
    HEADS.insert(1, (ax, BEN[0], BEN[1], .5, "center"))
    _top = max(a.get_position().y1 for a, _, _, _, _ in HEADS)
    for _a, _head, _gloss, _at, _ha in HEADS:
        _p = _a.get_position()
        _x = _p.x0 + _at * _p.width
        fig.text(_x, _top + .105, _head, ha=_ha, va="bottom",
                 weight="bold", fontsize=FS["lab"] - 3)
        if _gloss:
            fig.text(_x, _top + .085, _gloss, ha=_ha, va="top",
                     multialignment=_ha,
                     fontsize=FS["lab"] - 4)

    _vh = vx.get_position().height * fig.get_figheight()
    vx.set_ylim(TOP - max(_vh / 0.23, len(tv) + 2.4), TOP)
    if valuable is not None:
        # the arrow leaves the box's top edge straight under the price,
        # so it is one vertical line however the two boxes are sized
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        vb = valuable.get_bbox_patch().get_window_extent(rend)
        pb = price_box.get_window_extent(rend)
        vx.annotate("", xy=(.5, 0), xycoords=price_box,
                    xytext=(0, (vb.y1 - pb.y0) * 72 / fig.dpi),
                    textcoords="offset points", annotation_clip=False,
                    arrowprops=dict(arrowstyle="->", color="#b03020",
                                    lw=1.5, shrinkA=0, shrinkB=3))
    plt.savefig(out, dpi=200, bbox_inches="tight", pad_inches=.02)
    plt.savefig(out.rsplit(".", 1)[0] + ".pdf",
                bbox_inches="tight", pad_inches=.02)
    for a in ORDER:
        v = [mu[(s, a)] for s in sets if mu[(s, a)] == mu[(s, a)]]
        print(f"{a:10s} mean {st.fmean(v):6.2f}  ({len(v)} sets)"
              f"  {secs.get(a, 0):,.0f}s")
    for n, v, sv, c in tv:
        print(f"  {n:14s} {v:6.2f} {c:9,.0f}s  rank {RK[n]}")


if __name__ == "__main__": main()
