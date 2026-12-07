#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
notbad_eg: experiments, baselines (XTREE, ...) and tests for the
notbad paper. data.py: columns, tables, labels. slope.py: acquire,
other planners, stats. notbad.py: the method itself.
usage: ./notbad_eg.py [--key value ...] [--name ...]
  --name runs test_name(); --key value sets the.key; --all runs all.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
"""
import os, sys, traceback
from time import perf_counter as time
from math import exp
from random import choice, random, sample, seed
from slope import *
from notbad import *

# xtree: XTREE-lite, with the sub and cuts it adds to Num and Sym
# (named sub4Num etc.; methods() attaches them)
# column extras ---------------------------------------------------------
def sub4Num(i, o):                     # i minus o (o's values were in i)
  u = Num(i.txt, i.at); u.n, u.lo, u.hi = i.n - o.n, i.lo, i.hi
  if u.n > 0:
    u.mu = (i.n * i.mu - o.n * o.mu) / u.n
    u.m2 = max(0, i.m2 - o.m2 - o.n * u.n / i.n * (o.mu - u.mu) ** 2)
  return u

def cuts4Num(i, rows, y):              # (score, col, v); x <= v goes left
  ys, left = Num(), Num()
  xy = sorted((r[i.at], ys.add(y(r))) for r in rows if r[i.at] != "?")
  for j, (x, v) in enumerate(xy[:-1]):
    left.add(v)
    if x != xy[j + 1][0] and min(left.n, ys.n - left.n) >= the.leaf:
      right = ys.sub(left)
      yield left.n * left.sd() + right.n * right.sd(), i, x

def cuts4Sym(i, rows, y):              # (score, col, v); x == v goes left
  ys, has = Num(), {}
  for r in rows:
    if (v := r[i.at]) != "?":
      has[v] = has.get(v) or Num()
      has[v].add(ys.add(y(r)))
  for v, left in has.items():
    if min(left.n, ys.n - left.n) >= the.leaf:
      right = ys.sub(left)
      yield left.n * left.sd() + right.n * right.sd(), i, v

methods(globals())                     # sub4Num -> Num.sub, ...

# tree ------------------------------------------------------------------
def goes(col, v, x):                   # does x go left at cut (col, v)?
  return x == "?" or (x <= v if isa(col, Num) else x == v)

# Regression tree on y(row): each node takes the cut (any x column)
# with the least size-weighted sd of y. Stops when no cut leaves
# the.leaf rows a side. A leaf keeps its rows.
class Tree(Box):
  def __init__(i, data, rows, y):
    i.rows, i.ys = rows, Num()
    for r in rows: i.ys.add(y(r))
    cut = min((c for col in data.x for c in col.cuts(rows, y)),
              key=lambda c: c[0], default=None)
    if cut:
      _, i.col, i.v = cut
      i.yes = Tree(data, [r for r in rows if i.left(r)], y)
      i.no  = Tree(data, [r for r in rows if not i.left(r)], y)
  def left(i, row): return goes(i.col, i.v, row[i.col.at])
  def leaf(i, row):
    return i if not i.col else (i.yes if i.left(row) else i.no).leaf(row)
  def leaves(i, path=()):              # (cuts that lead here, leaf)
    if not i.col: yield path, i; return
    yield from i.yes.leaves(path + ((i.col, i.v, True),))
    yield from i.no.leaves(path + ((i.col, i.v, False),))
  def show(i, lvl=0, pre="all"):
    print(f"{i.ys.mu:.2f} {i.ys.n:4}  {'|  ' * lvl}{pre}")
    if i.col:
      lt, gt = ("<=", ">") if isa(i.col, Num) else ("==", "!=")
      i.yes.show(lvl + 1, f"{i.col.txt} {lt} {say(i.v)}")
      i.no.show(lvl + 1, f"{i.col.txt} {gt} {say(i.v)}")

# planner ---------------------------------------------------------------
# XTREE-lite: a tree on the labels; jump to the better leaf (lower mean
# d2h) whose cuts the row breaks least; give the first k broken columns
# that leaf's mid values.
def xtree(data, lab):
  tree = Tree(data, lab.rows, lab.d2h)
  leaves = list(tree.leaves())
  def broken(row, path):               # columns whose cuts row fails
    out = {}
    for col, v, yes in path:
      if goes(col, v, row[col.at]) != yes: out[col.at] = col
    return list(out.values())
  def plan(row, k):
    here, new = tree.leaf(row).ys.mu, row[:]
    ok = [(len(broken(row, p)), l.ys.mu, p, l) for p, l in leaves
          if l.ys.mu < here]
    if ok:
      _, _, path, leaf = min(ok, key=lambda t: t[:2])
      cols = clone(data, leaf.rows).cols
      for col in broken(row, path)[:k]:
        if cols[col.at].n: new[col.at] = cols[col.at].mid()
    return new
  return plan


# experiments -----------------------------------------------------------
def sets():                            # the 62 data sets' names
  here = os.path.dirname(os.path.abspath(__file__))
  return [l.strip() for l in open(here + "/../runs/active-sets.txt")
          if l.strip()]

ARMS = {"acquire": (acquireBestRest, nn), "random ": (acquireRand, nn)}

def runs(data, arms):                  # arm -> one score per fold
  out = {arm: [] for arm in arms}
  for f, (train, test) in enumerate(xval(data.rows)):
    for arm, (trainer, tester) in arms.items():
      seed(the.seed + f)                 # same pool for every arm
      out[arm] += [optimize(data, train, test, trainer, tester)]
  return out

# RQ0 on one fold: rank agreement (rho) and mean gains, on 50 test rows.
def assess(data, train, test, n=50):
  lab, y = acquireBestRest(data, train), data.disty
  guess, plan = nn(data, lab), planner(data, lab)
  rs = sample(test, min(n, len(test)))
  y0, y1 = [y(r) for r in rs], [guess(r) for r in rs]
  y2 = [oracle(data, test, r, r) for r in rs]     # no change
  news = [plan(r) for r in rs]
  p1 = [guess(x) for x in news]
  p2 = [oracle(data, test, r, x) for r, x in zip(rs, news)]
  gap = lambda xs, ys: sum(a - b for a, b in zip(xs, ys)) / len(rs)
  return Box(guess=spearman(y1, y0), oracle=spearman(y2, y0),
             err=sum(abs(a - b) for a, b in zip(y2, y0)) / len(rs),
             planned=spearman(p1, p2), promised=gap(y1, p1),
             got=gap(y0, p2), null=gap(y0, y2))

# RQ2 on one fold: mean gain of top-k plans, for each k, on rows from
# the worse half of test (the evaluator picks). Gain = referee(old) -
# referee(new), same neighbours both times: k=0 scores exactly 0, and
# regression to the mean cancels out.
def sweep(data, train, test, ks, n=50):
  plan, y = topk(data, acquireBestRest(data, train)), data.disty
  worse = sorted(test, key=y)[len(test) // 2:]
  rs, out = sample(worse, min(n, len(worse))), [0] * len(ks)
  for r in rs:
    ref = referee(data, test, r)
    for i, k in enumerate(ks):
      out[i] += (ref(r) - ref(plan(r, k))) / len(rs)
  return out

# --x runs test_x() or eg_x() (seed reset first); --k v sets the.k = v.
# Planner shoot-out on one data set: per fold, every planner gets the
# same labels, the same 100 random test rows and the same referee.
# Per planner: mean win gain, attributes changed, plan's distance to
# its nearest real test row (plausibility).
def randk(data, lab):                  # baseline: k random x columns,
  def plan(row, k):                    # each set to a random label's
    new = row[:]
    for c in sample(data.x, min(k, len(data.x))):
      new[c.at] = choice(lab.rows)[c.at]
    return new
  return plan

def xk(data, lab):                     # top-k, but with the k that
  xt, tk = xtree(data, lab), topk(data, lab)   # XTREE used on this row
  def plan(row, k):
    return tk(row, sum(a != b for a, b in zip(row, xt(row, k))))
  return plan

def hybrid(data, lab):                 # XTREE's changes first, then top-k
  xt, tk = xtree(data, lab), topk(data, lab)   # fills up to k changes
  def plan(row, k):
    new = xt(row, k)
    left = k - sum(a != b for a, b in zip(row, new))
    return tk(new, left) if left > 0 else new
  return plan

PLANNERS = {"nudge": (topk, k4or8), "nbn": (nbn, k4or8),
            "xtree": (xtree, lambda d: len(d.x)),
            "alves": (alves, k4or8),
            "random": (randk, k4or8), "hybrid": (hybrid, k4or8)}

def shootout(data, planners=PLANNERS, n=100, labels=0):
  out = {p: [0, 0, 0, 0, 0] for p in planners}  # gain,changes,far,n,secs
  for f, (train, test) in enumerate(xval(data.rows)):
    seed(the.seed + f)
    lab = (clone(data, sample(train, min(labels, len(train))), Labels)
           if labels else acquireBestRest(data, train))
    lab.train = train                  # x only: VAE, DiCE feature ranges
    plans = {}
    for p, (mk, kf) in planners.items():
      t = time(); plans[p] = (mk(data, lab), kf(data))
      out[p][4] += time() - t
    if labels: seed(the.seed + f + 10**6)   # same test rows in any run
    rs = sample(test, min(n, len(test)))
    for p, (plan, k) in plans.items():
      t = time()
      if hasattr(plan, "prep"): plan.prep(rs, k)   # batch planners
      out[p][4] += time() - t
    for r in rs:
      near = [t for t in sample(test, min(the.near, len(test)))
              if t is not r]
      y0 = data.disty(data.nearest(near, r))
      for p, (plan, k) in plans.items():
        t = time(); new = plan(r, k); out[p][4] += time() - t
        nb = data.nearest(near, new)
        o = out[p]
        o[0] += data.win(data.disty(nb)) - data.win(y0)
        o[1] += sum(a != b for a, b in zip(r, new))
        o[2] += data.distx(new, nb); o[3] += 1
  return {p: [o[0]/o[3], o[1]/o[3], o[2]/o[3], o[4]]
          for p, o in out.items()}

def eg_shootout():                     # one file: print per planner
  for p, (g, k, d, t) in shootout(Tbl(csv(the.file))).items():
    print(f"{p:7} win gain {g:+.3f}  changes {k:4.1f}  far {d:.3f}"
          f"  secs {t:.2f}")

def eg_shootall():                     # 62 sets -> one line per set
  names = sets()
  for name in names:
    data = Tbl(csv(f"~/gits/moot/optimize/{name}.csv"))
    res = shootout(data)
    print(name, len(data.x), *[f"{p}:{g:.4f}:{k:.2f}:{d:.4f}:{t:.3f}"
          for p, (g, k, d, t) in res.items()], flush=True)

# TabICL as guesser: regress d2h on the labels (y via Labels only);
# per row, try k-sized moves toward 8 goals (best centroid, 7 best
# labels); keep the move TabICL scores best. Batched per fold (prep).
def tabicl(data, lab):
  import numpy as np
  from tabicl import TabICLRegressor
  codes = {c.at: {v: j for j, v in enumerate(c.has)}
           for c in data.x if isa(c, Sym)}
  def enc(c, v):
    if v == "?": return c.mu if isa(c, Num) else -1
    return v if isa(c, Num) else codes[c.at].get(v, -1)
  X = lambda rows: np.array([[enc(c, r[c.at]) for c in data.x]
                             for r in rows], dtype=float)
  m = TabICLRegressor(device="cpu", n_jobs=1, random_state=1)
  m.fit(X(lab.rows), [lab.d2h(r) for r in lab.rows])
  goals = [mids(data, best(data, lab))] + sorted(lab.rows, key=lab.d2h)[:7]
  memo, g = {}, len(goals)
  def prep(rows, k):
    cands = [toward(data, r, goal, k) for r in rows for goal in goals]
    ys = m.predict(X(cands))
    for i, r in enumerate(rows):
      j = min(range(g), key=lambda j: ys[i * g + j])
      memo[id(r)] = cands[i * g + j]
  def plan(row, k):
    if id(row) not in memo: prep([row], k)
    return memo[id(row)]
  plan.prep = prep
  return plan

# DiCE and REVISE plan via a best-vs-rest classifier on the labels
# (y via Labels only). Feature ranges, and REVISE's VAE, use train x.
# Raw = whatever the method returns; "@k" keeps its k biggest changes.
def spec(data, rows):                  # per x col: (col, lo, hi) or cats
  out = []
  for c in data.x:
    vs = [r[c.at] for r in rows if r[c.at] != "?"]
    out.append((c, min(vs), max(vs)) if isa(c, Num) else
               (c, sorted({str(v) for v in vs}), None))
  return out

def _revise(data, lab, lam=.5, iters=1000, steps=2000):
  import torch
  from torch import nn
  torch.manual_seed(the.seed)
  sp = spec(data, lab.train)
  def enc(r):                          # nums min-max, syms one-hot
    out = []
    for c, a, b in sp:
      v = r[c.at]
      if isa(c, Num): out.append(((c.mid() if v == "?" else v) - a)
                                 / (b - a + 1E-32))
      else: out += [float(str(v) == s) for s in a]
    return out
  def dec(vec, row):                   # vector -> row (y cells kept)
    new, j = row[:], 0
    for c, a, b in sp:
      if isa(c, Num):
        new[c.at] = a + min(1, max(0, vec[j])) * (b - a); j += 1
      else:
        s = a[max(range(len(a)), key=lambda i: vec[j + i])]; j += len(a)
        new[c.at] = row[c.at] if s == str(row[c.at]) else thing(s)
    return new
  T = lambda rs: torch.tensor([enc(r) for r in rs], dtype=torch.float32)
  X, d = T(lab.train), len(enc(lab.train[0]))
  def mlp(*ws):              # CARLA layout: Linear,BN,ReLU...
    ls = []
    for a, b in zip(ws, ws[1:]): ls += [nn.Linear(a, b), nn.BatchNorm1d(b),
                                        nn.ReLU()]
    return nn.Sequential(*ls)
  enc_, dec_ = mlp(d, 64, 32), mlp(8, 32, 64)  # VAE [d,64,32,8]
  mu_e, lv_e = nn.Sequential(enc_, nn.Linear(32, 8)), \
               nn.Sequential(enc_, nn.Linear(32, 8))
  mu_d = nn.Sequential(dec_, nn.Linear(64, d), nn.BatchNorm1d(d),
                       nn.Sigmoid())
  ps = list(mu_e.parameters()) + list(lv_e[1].parameters()) + \
       list(mu_d.parameters())
  opt = torch.optim.Adam(ps, lr=1e-3, weight_decay=1e-6)
  for _ in range(steps):               # fixed steps, not 5 epochs
    x = X[torch.randint(len(X), (32,))]
    mu, lv = mu_e(x), lv_e(x)
    z = mu + torch.exp(.5 * lv) * torch.randn_like(mu)
    loss = (((mu_d(z) - x) ** 2).sum()  # per-row ELBO (CARLA's collapses)
            - .5 * torch.sum(1 + lv - mu.pow(2) - lv.exp())) / 32
    opt.zero_grad(); loss.backward(); opt.step()
  good = {id(r) for r in best(data, lab)}
  Y = torch.tensor([[float(id(r) in good)] for r in lab.rows])
  clf = nn.Sequential(nn.Linear(d, 18), nn.ReLU(), nn.Linear(18, 9),
                      nn.ReLU(), nn.Linear(9, 3), nn.ReLU(),
                      nn.Linear(3, 1), nn.Sigmoid())   # CARLA ann
  opt = torch.optim.Adam(clf.parameters(), lr=1e-2)
  XL = T(lab.rows)
  for _ in range(500):
    loss = nn.functional.binary_cross_entropy(clf(XL), Y)
    opt.zero_grad(); loss.backward(); opt.step()
  for m in (mu_e, lv_e, mu_d, clf): m.eval()
  for p in ps + list(clf.parameters()): p.requires_grad_(False)
  memo = {}
  def prep(rows, k):                   # all rows at once: Adam is per-cell
    rows = [r for r in rows if id(r) not in memo]
    if not rows: return
    x = T(rows)
    z = mu_e(x).clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=.1)
    best_cf, best_l = x.clone(), torch.full((len(rows),), float("inf"))
    for _ in range(iters):
      cf = mu_d(z)
      p = clf(cf).squeeze(1)
      l = nn.functional.binary_cross_entropy(p, torch.ones_like(p),
            reduction="none") + lam * (cf - x).abs().sum(1)
      ok = (p > .5) & (l < best_l)
      best_cf[ok], best_l[ok] = cf[ok].detach(), l[ok].detach()
      opt.zero_grad(); l.sum().backward(); opt.step()
    for r, v in zip(rows, best_cf.tolist()):
      new = dec(v, r) if any(v != w for v, w in zip(v, enc(r))) else r
      memo[id(r)] = new
  def plan(row, k):
    if id(row) not in memo: prep([row], k)
    return memo[id(row)]
  plan.prep = prep
  return plan

def _dice(data, lab):
  import io, warnings, dice_ml, pandas as pd
  from contextlib import redirect_stdout
  from sklearn.compose import ColumnTransformer
  from sklearn.ensemble import RandomForestClassifier
  from sklearn.pipeline import Pipeline
  from sklearn.preprocessing import OneHotEncoder
  warnings.filterwarnings("ignore")
  sp = spec(data, lab.train)
  num = [c.txt for c, a, b in sp if b is not None]
  cat = [c.txt for c, a, b in sp if b is None]
  def df(rows):
    return pd.DataFrame({c.txt: [(c.mid() if r[c.at] == "?" else
                                  r[c.at]) if b is not None else
                                 str(r[c.at]) for r in rows]
                         for c, a, b in sp})
  good = {id(r) for r in best(data, lab)}
  y = [int(id(r) in good) for r in lab.rows]
  pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"),
                            cat)], remainder="passthrough")
  m = Pipeline([("p", pre), ("f", RandomForestClassifier(
                  random_state=the.seed))]).fit(df(lab.rows), y)
  feats = {c.txt: ([a, b] if b is not None else a) for c, a, b in sp}
  d = dice_ml.Data(features=feats, outcome_name="_best",
                   continuous_features_precision={})
  exp = dice_ml.Dice(d, dice_ml.Model(model=m, backend="sklearn"),
                     method="random")
  memo = {}
  def plan(row, k):
    if id(row) not in memo: memo[id(row)] = one(row)
    return memo[id(row)]
  def one(row):
    try:
      with redirect_stdout(io.StringIO()):       # DiCE prints misses
        cf = exp.generate_counterfactuals(df([row]), total_CFs=1,
               desired_class=1, random_seed=the.seed, verbose=False)
      got = cf.cf_examples_list[0].final_cfs_df
    except Exception: got = None
    if got is None or len(got) == 0: return row
    new = row[:]
    for c, a, b in sp:
      v = got.iloc[0][c.txt]
      if b is not None:
        if row[c.at] == "?" and v == c.mid(): continue
        new[c.at] = v
      elif str(v) != str(row[c.at]): new[c.at] = thing(str(v))
    return new
  return plan

def shared(build):                     # one raw CF planner per fold,
  def mk(data, lab, cap=False):        # shared by raw and "@k" variants
    if build.__name__ not in lab: lab[build.__name__] = build(data, lab)
    raw = lab[build.__name__]
    def plan(row, k):
      new = raw(row, k)
      return toward(data, row, new, k) if cap else new
    if hasattr(raw, "prep"): plan.prep = raw.prep
    return plan
  return mk

# Reinforcement learning: Alibi's CounterfactualRLTabular (Samoilescu et
# al. 2021). A DDPG actor learns, in an autoencoder's latent space, the
# change that makes a best/rest random forest (trained on the labels
# only) say "best". The autoencoder and the actor's practice use train x.
def _cfrl(data, lab):
  import warnings, numpy as np, torch, torch.nn as nn
  from torch.utils.data import DataLoader, Dataset
  from sklearn.ensemble import RandomForestClassifier
  from alibi.explainers import CounterfactualRLTabular
  from alibi.explainers.backends.cfrl_tabular import get_he_preprocessor
  from alibi.models.pytorch import HeAE
  from alibi.models.pytorch.cfrl_models import ADULTEncoder, ADULTDecoder
  warnings.filterwarnings("ignore"); torch.manual_seed(the.seed)
  torch.set_num_threads(1)             # many jobs at once: no oversubscription
  xs = sorted(data.x, key=lambda c: isa(c, Sym))        # nums first
  nnum = sum(isa(c, Num) for c in xs)
  cats = {j: sorted(c.has, key=str) for j, c in enumerate(xs)
          if isa(c, Sym)}
  def enc(r):                          # ? -> the column's mid
    out = []
    for j, c in enumerate(xs):
      v = c.mid() if r[c.at] == "?" else r[c.at]
      out += [cats[j].index(v) if j in cats else float(v)]
    return out
  A = lambda rows: np.array([enc(r) for r in rows], dtype=np.float32)
  good = {id(r) for r in best(data, lab)}
  rf = RandomForestClassifier(random_state=the.seed).fit(
         A(lab.rows), [int(id(r) in good) for r in lab.rows])
  X = A(lab.train)
  cmap = {j: [str(v) for v in vs] for j, vs in cats.items()}
  names = [c.txt for c in xs]
  pre, inv = get_he_preprocessor(X=X, feature_names=names,
                                 category_map=cmap, feature_types={})
  Xp = pre(X).astype(np.float32)
  outs = ([nnum] if nnum else []) + [len(v) for v in cats.values()]
  ae = HeAE(encoder=ADULTEncoder(hidden_dim=128, latent_dim=15),
            decoder=ADULTDecoder(hidden_dim=128, output_dims=outs))
  ys = (([torch.tensor(Xp[:, :nnum])] if nnum else []) +
        [torch.tensor(X[:, j]).long() for j in cats])
  ae.compile(optimizer=torch.optim.Adam(ae.parameters(), lr=1e-3),
             loss=([nn.MSELoss()] if nnum else []) +
                  [nn.CrossEntropyLoss()] * len(cats),
             loss_weights=[1.] * len(outs), metrics={})
  class DS(Dataset):
    def __len__(i): return len(Xp)
    def __getitem__(i, k): return torch.tensor(Xp[k]), [t[k] for t in ys]
  quiet(lambda: ae.fit(DataLoader(DS(), batch_size=128, shuffle=True),
                       epochs=50))
  ex = CounterfactualRLTabular(
         predictor=rf.predict_proba, encoder=ae.encoder,
         decoder=ae.decoder, latent_dim=15, encoder_preprocessor=pre,
         decoder_inv_preprocessor=inv, coeff_sparsity=.5,
         coeff_consistency=.5, category_map=cmap, feature_names=names,
         backend="pytorch", train_steps=the.rlsteps,
         batch_size=min(100, len(X)),
         seed=the.seed, num_workers=0)
  quiet(lambda: ex.fit(X=X))
  memo = {}
  def prep(rows, k):                   # one batch per fold
    cf = quiet(lambda: ex.explain(A(rows), Y_t=np.array([1]), C=[],
                                  batch_size=100)).data["cf"]["X"]
    for r, x in zip(rows, cf):
      new = r[:]
      for j, c in enumerate(xs):
        if r[c.at] == "?": continue
        v = cats[j][int(x[j])] if j in cats else float(x[j])
        if j not in cats and isa(r[c.at], int): v = round(v)
        if v != r[c.at]: new[c.at] = v
      memo[id(r)] = new
  def plan(row, k): return memo[id(row)]
  plan.prep = prep
  return plan

def quiet(fn):                         # run fn; swallow its printing
  import io
  from contextlib import redirect_stdout, redirect_stderr
  with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
    return fn()

revise, dice = shared(_revise), shared(_dice)
cfrl = shared(_cfrl)

# Metaheuristics. Both score mutants by the labelled rows only: SA by
# the d2h of the nearest label (1nn), NSGA-III by that label's goals,
# one objective per goal. Both: <= k changes, 1000 evaluations.
def changed(a, b): return sum(x != y for x, y in zip(a, b))

def sa(data, lab, steps=1000, t0=.1):
  guess = nn(data, lab)
  def plan(row, k):
    now = most = row; e = emost = guess(row)
    for i in range(steps):
      c, new = choice(data.x), now[:]
      new[c.at] = row[c.at] if random() < .2 else choice(lab.rows)[c.at]
      if changed(row, new) > k: continue
      en, t = guess(new), t0 * (1 - i / steps) + 1E-32
      if en <= e or random() < exp((e - en) / t): now, e = new, en
      if (e, changed(row, now)) < (emost, changed(row, most)):
        most, emost = now, e
    return most
  return plan

PLANNERS["sa"] = (sa, k4or8)

def nsga3(data, lab, pop=52, gens=20):
  import numpy as np
  from pymoo.algorithms.moo.nsga3 import NSGA3
  from pymoo.core.problem import Problem
  from pymoo.core.repair import Repair
  from pymoo.optimize import minimize
  from pymoo.util.ref_dirs import get_reference_directions
  sp = spec(data, lab.train)
  num = [b is not None for c, a, b in sp]
  def code(c, a, b, v):                # cell -> number; ? -> nan
    if v == "?": return np.nan
    if b is not None: return c.norm(v)
    return float(a.index(str(v))) if str(v) in a else -1.0
  L = np.array([[code(c, a, b, r[c.at]) for c, a, b in sp]
                for r in lab.rows])
  Y = np.array([[(c.mid() if r[c.at] == "?" else r[c.at]) *
                 (-1 if c.goal else 1) for c in data.y] for r in lab.rows])
  ys = np.array([lab.d2h(r) for r in lab.rows])
  isn = np.array(num)
  def near(M):                         # slope's distx, vectorised: 1nn
    a, b = M[:, None, :], L[None, :, :]
    na, nb = np.isnan(a), np.isnan(b)
    a2 = np.where(na, (b < .5).astype(float), a)
    b2 = np.where(nb, (a2 < .5).astype(float), b)
    d = np.where(isn, np.abs(a2 - b2), (a != b).astype(float))
    d = np.where(na & nb, 1.0, d)
    return np.argmin((d ** the.p).sum(2), axis=1)
  lo = np.array([a if b is not None else 0 for c, a, b in sp], float)
  hi = np.array([b if b is not None else len(a) - 1E-6
                 for c, a, b in sp], float)
  m = len(data.y)
  dirs = (np.array([[1.0]]) if m == 1 else
          get_reference_directions("energy", m, pop, seed=the.seed))
  def plan(row, k):
    x0 = np.array([(c.mid() if row[c.at] == "?" else row[c.at])
                   if b is not None else
                   (a.index(str(row[c.at])) + .5
                    if str(row[c.at]) in a else 0.5)
                   for c, a, b in sp], float)
    def cells(X):                      # decision vector -> coded cells
      C = np.empty_like(X)
      for j, (c, a, b) in enumerate(sp):
        C[:, j] = ([c.norm(v) for v in X[:, j]] if b is not None
                   else np.floor(X[:, j]))
      return C
    c0 = cells(x0[None, :])[0]
    keep = np.array([row[c.at] == "?" for c, a, b in sp])
    class Cap(Repair):                 # keep the k biggest changes
      def _do(self, problem, X, **kw):
        C = cells(X)
        gap = np.where(isn, np.abs(C - c0), (C != c0).astype(float))
        for i in range(len(X)):
          off = np.argsort(-gap[i])[k:]
          X[i, off] = x0[off]
        return X
    class P(Problem):
      def _evaluate(self, X, out, *a, **kw):
        C = np.where(keep & (X == x0), np.nan, cells(X))
        out["F"] = Y[near(C)]
    res = minimize(P(n_var=len(sp), n_obj=m, xl=lo, xu=hi),
                   NSGA3(ref_dirs=dirs, pop_size=pop, repair=Cap()),
                   ("n_gen", gens), seed=the.seed, verbose=False)
    X = res.pop.get("X")
    C = np.where(keep & (X == x0), np.nan, cells(X))
    j = min(range(len(X)), key=lambda i: (ys[near(C[i:i+1])[0]],
                                          (X[i] != x0).sum()))
    new = row[:]
    for t, (c, a, b) in enumerate(sp):
      if X[j, t] != x0[t]:
        new[c.at] = X[j, t] if b is not None else thing(a[int(X[j, t])])
    return new
  plan.near, plan.code, plan.sp = near, code, sp   # for test_nsga3
  return plan

def eg_equalk():                       # 62 sets: XTREE vs top-k at its k
  names = sets()
  ps = {"xtree": (xtree, lambda d: len(d.x)),
        "topk@xk": (xk, lambda d: len(d.x)), "nudge": (topk, k4or8)}
  for name in names:
    data = Tbl(csv(f"~/gits/moot/optimize/{name}.csv"))
    print(name, len(data.x), *[f"{p}:{g:.4f}:{k:.2f}:{d:.4f}:{t:.3f}"
          for p, (g, k, d, t) in shootout(data, ps).items()], flush=True)

def eg_hybrid():                       # 62 sets: Nudge vs XTREE + top-k
  names = sets()
  ps = {"nudge": (topk, k4or8), "hybrid48": (hybrid, k4or8)}
  for name in names:
    data = Tbl(csv(f"~/gits/moot/optimize/{name}.csv"))
    print(name, len(data.x), *[f"{p}:{g:.4f}:{k:.2f}:{d:.4f}:{t:.3f}"
          for p, (g, k, d, t) in shootout(data, ps).items()], flush=True)

def eg_smallk():                       # 62 sets: top-k vs hybrid, k=1..3
  names = sets()
  ps = {}
  for k in (1, 2, 3):
    ps[f"topk{k}"] = (topk, lambda d, k=k: k)
    ps[f"hybrid{k}"] = (hybrid, lambda d, k=k: k)
  for name in names:
    data = Tbl(csv(f"~/gits/moot/optimize/{name}.csv"))
    print(name, len(data.x), *[f"{p}:{g:.4f}:{k:.2f}:{d:.4f}:{t:.3f}"
          for p, (g, k, d, t) in shootout(data, ps).items()], flush=True)

def rndnudge(data, lab):               # Nudge on random labels, same fold
  return topk(data, acquireRand(data, lab.train))

def eg_rndnudge():                     # 62 sets: acq:nudge vs rnd:nudge
  names = sets()
  ps = {"nudge": (topk, k4or8), "rnd:nudge": (rndnudge, k4or8)}
  for name in names:
    data = Tbl(csv(f"~/gits/moot/optimize/{name}.csv"))
    print(name, len(data.x), *[f"{p}:{g:.4f}:{k:.2f}:{d:.4f}:{t:.3f}"
          for p, (g, k, d, t) in shootout(data, ps).items()], flush=True)

# BINGO (Ganguly & Menzies): divide rows by d FastMap dimensions x b
# equal-width bins; count cells holding >= 2d rows. BINGO = more
# dimensions or bins does not mean more such cells. x only: no labels.
def corners(data, rows, d):            # d+1 far-apart rows
  some = sample(rows, min(64, len(rows)))
  ps = [choice(some)]
  while len(ps) <= d:
    far = sorted(some, key=lambda r: sum(data.distx(r, p) for p in ps))
    ps.append(far[int(.9 * (len(far) - 1))])
  return ps

def projector(data, ps):               # row -> 0..1 on each corner pair
  cs = [data.distx(a, b) or 1E-32 for a, b in zip(ps, ps[1:])]
  def project(r):
    ds = [data.distx(r, p) for p in ps]
    return [(ds[j]**2 + c*c - ds[j+1]**2) / (2*c*c)
            for j, c in enumerate(cs)]
  return project

def cells(xs, d, b):                   # cells of >= 2d rows; rows in them
  seen = {}
  for x in xs:
    k = tuple(max(0, min(b - 1, int(v * b))) for v in x[:d])
    seen[k] = seen.get(k, 0) + 1
  big = [n for n in seen.values() if n >= 2 * d]
  return len(big), sum(big) / len(xs), len(seen)

def shuffled(data):                    # each x column permuted on its own
  rows = [r[:] for r in data.rows]
  for c in data.x:
    vs = sample([r[c.at] for r in rows], len(rows))
    for r, v in zip(rows, vs): r[c.at] = v
  return clone(data, rows)

def eg_bingo(reps=5):                  # 62 sets: real vs shuffled columns
  names = sets()
  for name in names:
    real = Tbl(csv(f"~/gits/moot/optimize/{name}.csv"))
    for kind, data in (("real", real), ("shuf", shuffled(real))):
      for rep in range(reps):
        seed(the.seed + rep)
        project = projector(data, corners(data, data.rows, 8))
        xs = [project(r) for r in data.rows]
        print(name, kind, rep, len(xs), len(data.x), *[
          "%s:%s:%s:%.3f:%s" % (d, b, *cells(xs, d, b))
          for d in range(3, 9) for b in range(3, 11)], flush=True)

# Static explanation: one ranked list of (attribute, value) for a whole
# data set. Rank x columns by how often Nudge changes them on the train
# rows (x only); values come from the best labels' centroid. Then apply
# the top j to every test row, j = 0..8: does more of it help more?
def explain(data, lab, train):
  goal = mids(data, best(data, lab))
  plan, n = topk(data, lab), {}
  for r in train:
    new = plan(r, k4or8(data))
    for c in data.x:
      if new[c.at] != r[c.at]: n[c.at] = n.get(c.at, 0) + 1
  cols = sorted(data.x, key=lambda c: -n.get(c.at, 0))
  return [(c, goal[c.at]) for c in cols if n.get(c.at)]

# Bootstrap map: resample the labels (no new labels). Per resample, the
# bin holding best's centroid gets +1, rest's gets -1 (same bin: 0).
# d = that sum / resamples, -1..1. Advice = bin of max d; sep = sum|d|/2,
# 0 = best and rest centroids always share a bin, 1 = never.
def bootmap(data, lab, cuts, n=100):   # col.at -> {bin: d}
  d = {c.at: {} for c in data.x}
  m = len(lab.rows); k = max(2, int(m ** the.bexp))
  for _ in range(n):
    rows = sorted((choice(lab.rows) for _ in range(m)), key=lab.d2h)
    for w, mid in ((1, mids(data, rows[:k])), (-1, mids(data, rows[k:]))):
      for c in data.x:
        v = binof(c, mid[c.at], cuts); d[c.at][v] = d[c.at].get(v, 0) + w/n
  return d

def onemap(data, lab, cuts, n=None):   # col.at -> {bin: w}: 1 sort, 2 mids
  rows = sorted(lab.rows, key=lab.d2h); k = max(2, int(len(rows) ** the.bexp))
  b, r = rows[:k], rows[k:]
  wb = 1 - sum(map(lab.d2h, b)) / len(b)  # +(1 - d2h) of best
  wr = sum(map(lab.d2h, r)) / len(r) - 1  # (d2h - 1) of rest
  d = {c.at: {} for c in data.x}
  for w, mid in ((wb, mids(data, b)), (wr, mids(data, r))):
    for c in data.x:
      v = binof(c, mid[c.at], cuts); d[c.at][v] = d[c.at].get(v, 0) + w
  return d

def sep(d): return sum(map(abs, d.values())) / 2

def eg_dosep(reps=5, n=100):           # one set: gain from top j picks
  import json
  data = Tbl(csv(the.file)); cuts = borders(data)
  ys = [data.disty(r) for r in data.rows]; room = sum(ys) / len(ys) - min(ys)
  k, folds = k4or8(data), []
  for f, (train, test) in enumerate(xval(data.rows, 5 * reps)):
    seed(the.seed + f)
    ps = picks(data, pairmap(data, acquireRand(data, train), cuts))
    g, rs = [0] * (k + 1), sample(test, min(n, len(test)))
    for r in rs:
      ref = referee(data, test, r)
      for j in range(k + 1):
        g[j] += (ref(r) - ref(advise(data, r, ps, j, cuts))) / room / len(rs)
    folds.append(dict(g=g, n=len(ps)))
  print(json.dumps(dict(set="/".join(the.file.split("/")[-2:])[:-4],
                        folds=folds)), flush=True)

def notbadner(data, lab, n=None):     # notbad as (row, k) -> row
  bp = notbad(data, lab, n)
  return lambda row, k: plan(data, bp, row, k)

def rndnotbad(data, lab):             # notbad, from random labels
  rnd = acquireRand(data, lab.train); rnd.train = lab.train
  return notbadner(data, rnd)

# Ablation: how much contrast does notbad need? Same random labels,
# bins, list and k; only the bin scores change.
#   0: count the best rows in a bin                  (no contrast)
#   1: best rows, each weighed by mean(rest) - d2h   (contrast in y)
#   2: 1, minus rest rows weighed by d2h - mean(best) (notbad as it is)
def sidemap(data, lab, cuts, sides):   # col.at -> {bin: score}
  best, rest = bestRest(lab)
  mu = lambda rows: sum(map(lab.d2h, rows)) / len(rows)
  mb, mr = mu(best), mu(rest)
  ws = [(b, len(rest) * (mr - lab.d2h(b)) if sides else 1) for b in best]
  if sides == 2: ws += [(r, -len(best) * (lab.d2h(r) - mb)) for r in rest]
  tw = sum(w for _, w in ws if w > 0) or 1
  d = {c.at: {} for c in data.x}
  for row, w in ws:
    for c in data.x:
      v = binof(c, row[c.at], cuts)
      if v != "?": d[c.at][v] = d[c.at].get(v, 0) + w / tw
  return d

def sided(sides):                      # planner maker for one ablation arm
  def mk(data, lab):
    lab.rnd = lab.rnd or acquireRand(data, lab.train)   # arms share labels
    cuts = borders(data, lab.rnd.rows)
    ps = picks(data, sidemap(data, lab.rnd, cuts, sides))
    return lambda row, k: advise(data, row, ps, k, cuts)
  return mk

def eg_sideline():                     # one set: notbad with 0, 1, 2 sides
  data = Tbl(csv(the.file))
  res = shootout(data, {f"rnd:notbad{j}": (sided(j), k4or8)
                        for j in (0, 1, 2)})
  name = "/".join(the.file.split("/")[-2:])[:-4]
  print(name, len(data.x), *[f"{p}:{g:.4f}:{k:.2f}:{d:.4f}:{t:.3f}"
        for p, (g, k, d, t) in res.items()], flush=True)

def eg_notbadline():                  # one set: nudge vs pair lists
  data = Tbl(csv(the.file))
  res = shootout(data, {"nudge": (topk, k4or8),
                        "acq:notbad": (notbadner, k4or8),
                        "rnd:notbad": (rndnotbad, k4or8)})
  name = "/".join(the.file.split("/")[-2:])[:-4]
  print(name, len(data.x), *[f"{p}:{g:.4f}:{k:.2f}:{d:.4f}:{t:.3f}"
        for p, (g, k, d, t) in res.items()], flush=True)

def eg_allline():                      # one set: cheap planners, all rows
  CHEAP = {"nudge": (topk, k4or8), "rnd:nudge": (rndnudge, k4or8),
           "rnd:static": (rndstatic, k4or8), "acq:notbad": (notbadner, k4or8),
           "rnd:notbad": (rndnotbad, k4or8), "nbn": (nbn, k4or8),
           "alves": (alves, k4or8), "xtree": (xtree, lambda d: len(d.x)),
           "random": (randk, k4or8), "hybrid": (hybrid, k4or8)}
  data = Tbl(csv(the.file))
  res = shootout(data, CHEAP, n=10 ** 9)
  name = "/".join(the.file.split("/")[-2:])[:-4]
  print(name, len(data.x), *[f"{p}:{g:.4f}:{k:.2f}:{d:.4f}:{t:.3f}"
        for p, (g, k, d, t) in res.items()], flush=True)

def eg_doseline():                     # one set: rnd:pairs, all test rows
  import json                          # gain by picks applied, by changes
  data = Tbl(csv(the.file)); K = 8
  g, n, g2, n2 = [0] * (K + 1), [0] * (K + 1), {}, {}
  for f, (train, test) in enumerate(xval(data.rows)):
    seed(the.seed + f)
    lab = acquireRand(data, train); lab.train = train
    plan = rndnotbad(data, lab)
    for r in test:
      near = [t for t in sample(test, min(the.near, len(test))) if t is not r]
      w0 = data.win(data.disty(data.nearest(near, r)))
      for j in range(K + 1):
        new = plan(r, min(j, k4or8(data)))
        x = data.win(data.disty(data.nearest(near, new))) - w0
        c = sum(a != b for a, b in zip(r, new))
        g[j] += x; n[j] += 1
        g2[c] = g2.get(c, 0) + x; n2[c] = n2.get(c, 0) + 1
  print(json.dumps(dict(set="/".join(the.file.split("/")[-2:])[:-4],
    k=k4or8(data), dose=[a / b for a, b in zip(g, n)],
    changes={c: [g2[c] / n2[c], n2[c]] for c in sorted(g2)})), flush=True)

KS = list(range(11)) + [12, 15, 20, 25, 30, 40]

def eg_kneepline(n=50):                # one set: rnd:pairs, j picks, worse
  data = Tbl(csv(the.file)); g = [0] * len(KS)   # half of test (evaluator)
  folds = list(xval(data.rows))
  for f, (train, test) in enumerate(folds):
    seed(the.seed + f)
    plan = notbadner(data, acquireRand(data, train), max(KS))
    worse = sorted(test, key=data.disty)[len(test) // 2:]
    rs = sample(worse, min(n, len(worse)))
    for r in rs:
      ref = referee(data, test, r)
      for i, k in enumerate(KS):
        g[i] += (data.win(ref(plan(r, k))) - data.win(ref(r))) / len(rs) / len(folds)
  name = "/".join(the.file.split("/")[-2:])[:-4]
  print(name, len(data.x), *["%.4f" % x for x in g], flush=True)

def eg_baline(n=100):                  # one set: rnd:pairs, mean win of
  data = Tbl(csv(the.file)); b = a = m = 0   # 100 test rows, before/after
  for f, (train, test) in enumerate(xval(data.rows)):
    seed(the.seed + f)
    plan = notbadner(data, acquireRand(data, train))
    for r in sample(test, min(n, len(test))):
      ref = referee(data, test, r)
      b += data.win(ref(r)); a += data.win(ref(plan(r, k4or8(data)))); m += 1
  name = "/".join(the.file.split("/")[-2:])[:-4]
  print(name, len(data.x), "%.4f %.4f" % (b / m, a / m), flush=True)

# Stop rules: how many of the list's changes to keep, from the row and
# the 45 labels only. Score each j-change plan by: cen = distx to the
# best rows' mid; nnb / nna = d2h of the nearest best / any label. Then
# "first": stop at the first change that does not lower the score
# (changes that leave the row as is are skipped); "min": keep the j
# with the lowest score (ties: fewest changes).
def stopk(data, row, ps, cuts, score, how):
  news = [advise(data, row, ps, j, cuts) for j in range(len(ps) + 1)]
  d = [score(new) for new in news]
  if how == "min": return min(range(len(d)), key=lambda j: (d[j], j))
  if how[0] == "e":                    # e.g. "e10": first j with 90% of
    eps, lo = int(how[1:]) / 100, min(d)  # the best possible drop
    return next(j for j in range(len(d)) if d[0] - d[j] >= (1 - eps) * (d[0] - lo))
  for j in range(1, len(d)):
    if news[j] != news[j - 1] and d[j] >= d[j - 1]: return j - 1
  return len(ps)

def massk(data, row, ps, cuts, eps, how):  # stop by the list's scores
  xs, j, new = [], 0, row             # x of each change that moves the row
  for j in range(1, len(ps) + 1):
    nxt = advise(data, row, ps, j, cuts)
    xs.append(ps[j - 1][2] if nxt != new else 0); new = nxt
  if how == "mass":                    # first j holding (1-eps) of the mass
    tot, c = sum(xs), 0
    for j, x in enumerate(xs, 1):
      c += x
      if c >= (1 - eps) * tot: return j
    return 0
  js = [j for j, x in enumerate(xs, 1) if x]  # changes that move the row
  ys = [xs[j - 1] for j in js]
  if not js: return 0
  if how == "gap":                     # stop before the biggest fall
    if len(ys) == 1: return js[0]
    i = max(range(len(ys) - 1), key=lambda i: ys[i] - ys[i + 1])
    return js[i]
  if how == "chord":                   # elbow of the cumulative mass
    cum = [sum(ys[:i + 1]) for i in range(len(ys))]
    n, top = len(cum), cum[-1] or 1
    far = lambda i: (cum[i] / top) - (i + 1) / n   # above the chord
    return js[max(range(n), key=far)]
  if how == "eff":                     # most score per distance moved
    eff = lambda i: sum(ys[:i + 1]) / (data.distx(row,
                    advise(data, row, ps, js[i], cuts)) + 1E-9)
    return js[max(range(len(js)), key=eff)]
  top = max(xs, default=0)             # "ratio": stop at a change < eps*top
  for j, x in enumerate(xs, 1):
    if x and x < eps * top: return j - 1
  return len(xs)

def kneedle(xs, ys):                   # index furthest above the chord
  sx = lambda v, vs: (v - vs[0]) / ((vs[-1] - vs[0]) or 1)
  return max(range(len(xs)), key=lambda i: (sx(ys[i], ys) - sx(xs[i], xs), -i))

def kneek(data, lab, row, bp, yhow, xhow):  # knee on the 4-or-8 list
  ps, cuts = bp.picks, bp.cuts
  news, ws, x = [row], [0], 0
  for j in range(1, len(ps) + 1):
    new = advise(data, row, ps, j, cuts)
    if new != news[-1]: news.append(new); ws.append(ws[-1] + ps[j - 1][2])
  if len(news) == 1: return row
  if yhow == "mass": ys = ws
  else:                                # predicted: -mean d2h, 3 nearest
    near = lambda r: sorted(lab.rows, key=lambda l: data.distx(r, l))[:3]
    ys = [-sum(map(lab.d2h, near(r))) / 3 for r in news]
  xs = (list(range(len(news))) if xhow == "k"
        else [data.distx(row, r) for r in news])
  return news[kneedle(xs, ys)]

def eg_stopline(n=100):                # one set: baline's rows, win after
  data = Tbl(csv(the.file)); m = 0     # k=1..4, k4or8, and stop rules
  names = [f"{s}_{h}" for s in ("cen", "nna") for h in ("first", "min")]
  names += ["all_first", "all_min"]    # cen, on the uncapped list
  names += [f"all_e{e}" for e in (5, 10, 20, 30)]
  names += ["bob_min", "bob_e20"]
  mass = [f"{h}{e}" for h in ("mass", "ratio") for e in (20, 30, 50)]
  mass += ["gap0", "chord0", "eff0"]
  knees = [f"knee_{y}_{x}" for y in ("mass", "pred") for x in ("k", "dx")]
  names += ["chb_min", "chb_first"]
  fix = (6, 8, 11, 15)                 # fixed caps, on the uncapped list
  w = dict(before=0, **{f"k{k}": 0 for k in (1, 2, 3, 4)}, k48=0,
           **{s: 0 for s in names + mass + knees},
           **{f"f{k}": 0 for k in fix})
  ks = {s: 0 for s in names + mass + knees}
  for f, (train, test) in enumerate(xval(data.rows)):
    seed(the.seed + f)
    lab = acquireRand(data, train); bp = notbad(data, lab)
    bpall = notbad(data, lab, 10 ** 6)  # every bin scoring > 0
    best = bestRest(lab)[0]; mid = mids(data, best)
    sc = dict(cen=lambda r: data.distx(r, mid),
              nnb=lambda r: lab.d2h(data.nearest(best, r)),
              nna=lambda r: lab.d2h(data.nearest(lab.rows, r)))
    sc["all"] = sc["cen"]
    bob = min(lab.rows, key=lab.d2h)   # best of best
    sc["bob"] = lambda r: data.distx(r, bob)
    sc["chb"] = lambda r: max(c.distx(r[c.at], mid[c.at]) for c in data.x)
    for r in sample(test, min(n, len(test))):
      ref = referee(data, test, r); m += 1
      win = lambda k: data.win(ref(plan(data, bp, r, k)))
      w["before"] += win(0); w["k48"] += win(k4or8(data))
      for k in (1, 2, 3, 4): w[f"k{k}"] += win(min(k, len(data.x)))
      for s in names:
        b = bpall if s[:3] in ("all", "bob", "chb") else bp
        k = stopk(data, r, b.picks, b.cuts, sc[s[:3]], s[4:])
        w[s] += data.win(ref(plan(data, b, r, k))); ks[s] += k
      for k in fix: w[f"f{k}"] += data.win(ref(plan(data, bpall, r, k)))
      for s in knees:
        _, yh, xh = s.split("_")
        new = kneek(data, lab, r, bp, yh, xh)
        w[s] += data.win(ref(new))
        ks[s] += sum(a != b for a, b in zip(new, r))
      for s in mass:
        h = s.rstrip("0123456789")
        k = massk(data, r, bpall.picks, bpall.cuts, int(s[len(h):]) / 100, h)
        w[s] += data.win(ref(plan(data, bpall, r, k))); ks[s] += k
  name = "/".join(the.file.split("/")[-2:])[:-4]
  print(name, len(data.x), *[f"{s}:{v / m:.4f}" for s, v in w.items()],
        *[f"k_{s}:{v / m:.2f}" for s, v in ks.items()], flush=True)

def eg_mapp():                         # 4 sets: pair map, fold 0 + 10-fold
  import json                          # cuts from each fold's 45 labels
  for name in ["config/SS-A", "misc/auto93", "process/nasa93dem",
               "misc/Wine_quality"]:
    data = Tbl(csv(f"~/gits/moot/optimize/{name}.csv"))
    seen, maps = {}, []
    key = lambda cuts, at, v: cuts[at][1].index(v) if at in cuts else v
    for f, (train, test) in enumerate(xval(data.rows)):
      seed(the.seed + f)
      lab = acquireRand(data, train); cuts = borders(data, lab.rows)
      d = pairmap(data, lab, cuts); maps.append((cuts, d))
      for at, v, x in picks(data, d):  # num bins matched by quintile
        seen[(at, key(cuts, at, v))] = seen.get((at, key(cuts, at, v)), 0) + 1
    cuts, d = maps[0]; cols = []
    chosen = picks(data, d)
    for c in data.x:
      mine = [(v, x) for at, v, x in chosen if at == c.at]
      if not mine: continue
      cols.append(dict(name=c.txt, bins=cuts[c.at][1] if c.at in cuts else None,
        d={str(v): x for v, x in d[c.at].items()},
        picks=[str(v) for v, x in mine], top=max(x for v, x in mine),
        folds={str(v): seen.get((c.at, key(cuts, c.at, v)), 0) for v in d[c.at]}))
    cols.sort(key=lambda x: -x["top"])
    print(json.dumps(dict(set=name, k=k4or8(data), nfolds=len(maps),
                          cols=cols)), flush=True)

def eg_mapc(): eg_mapb(how=onemap)     # 4 sets: 1-sort map, as JSON

def eg_mapb(n=100, how=bootmap):       # 4 sets: bootstrap map, as JSON
  import json
  for name in ["config/SS-A", "misc/auto93", "process/nasa93dem",
               "misc/Wine_quality"]:
    data = Tbl(csv(f"~/gits/moot/optimize/{name}.csv"))
    k, D, tops, advs, cuts = k4or8(data), {}, [], [], borders(data)
    folds = list(xval(data.rows))
    for f, (train, test) in enumerate(folds):
      seed(the.seed + f)
      d = how(data, acquireRand(data, train), cuts, n)
      tops.append(sorted(data.x, key=lambda c: -sep(d[c.at]))[:k])
      advs.append({c.at: max(d[c.at], key=d[c.at].get) for c in data.x})
      for c in data.x:
        for v, x in d[c.at].items():
          D[c.at] = D.get(c.at) or {}; D[c.at][v] = D[c.at].get(v, 0) + x/len(folds)
    cols = []
    for c in data.x:
      d = D[c.at]; adv = max(d, key=d.get)
      bins = cuts[c.at][1] if c.at in cuts else None
      cols.append(dict(name=c.txt, bins=bins, sep=sep(d), adv=str(adv),
        d={str(v): x for v, x in d.items()},
        top=sum(c in t for t in tops),
        agree=sum(a[c.at] == adv for a in advs)))
    cols.sort(key=lambda x: -x["sep"])
    print(json.dumps(dict(set=name, k=k, folds=len(folds), cols=cols[:k])),
          flush=True)

def eg_static(js=range(9), n=100):     # 62 sets: gain from top-j rules
  names = sets()
  for name in names:
    data = Tbl(csv(f"~/gits/moot/optimize/{name}.csv"))
    ys = [data.disty(r) for r in data.rows]
    room = sum(ys) / len(ys) - min(ys)
    gain, tops = [0] * len(js), []
    for f, (train, test) in enumerate(xval(data.rows)):
      seed(the.seed + f)
      lab = acquireRand(data, train)
      rules = explain(data, lab, train)
      tops.append([c.txt for c, v in rules[:3]])
      for r in sample(test, min(n, len(test))):
        ref = referee(data, test, r)
        for i, j in enumerate(js):
          new = r[:]
          for c, v in rules[:j]: new[c.at] = v
          gain[i] += (ref(r) - ref(new)) / room / (10 * min(n, len(test)))
    top1 = max(set(t[0] for t in tops), key=[t[0] for t in tops].count)
    agree = sum(t[0] == top1 for t in tops) / len(tops)
    print(name, len(data.x), "%.2f" % agree, top1,
          *["%.3f" % g for g in gain], flush=True)

def static(data, lab):                 # one rule list for every row
  rules = explain(data, lab, lab.train)
  def plan(row, k):
    new = row[:]
    for c, v in rules[:k]: new[c.at] = v
    return new
  return plan

def rndstatic(data, lab):              # static, from random labels
  rnd = acquireRand(data, lab.train); rnd.train = lab.train
  return static(data, rnd)

def eg_rndstatic():                    # 62 sets: nudge, rnd:nudge, static
  names = sets()
  ps = {"nudge": (topk, k4or8), "rnd:nudge": (rndnudge, k4or8),
        "rnd:static": (rndstatic, k4or8)}
  for name in names:
    data = Tbl(csv(f"~/gits/moot/optimize/{name}.csv"))
    print(name, len(data.x), *[f"{p}:{g:.4f}:{k:.2f}:{d:.4f}:{t:.3f}"
          for p, (g, k, d, t) in shootout(data, ps).items()], flush=True)

def eg_tabline():                      # one set: batch 1 + TabICL, 1 line
  data = Tbl(csv(the.file))
  res = shootout(data, {**PLANNERS, "tabicl": (tabicl, k4or8)})
  name = "/".join(the.file.split("/")[-2:])[:-4]
  print(name, len(data.x), *[f"{p}:{g:.4f}:{k:.2f}:{d:.4f}:{t:.3f}"
        for p, (g, k, d, t) in res.items()], flush=True)

CF = {"revise": (revise, k4or8),
      "revise@k": (lambda d, l: revise(d, l, True), k4or8),
      "dice": (dice, k4or8),
      "dice@k": (lambda d, l: dice(d, l, True), k4or8)}

# Label sweep: every planner gets the.labels random labels (same ones).
def sweepline(planners):
  data = Tbl(csv(the.file))
  res = shootout(data, {"notbad2": (notbadner, k4or8), **planners},
                 labels=the.labels)
  name = "/".join(the.file.split("/")[-2:])[:-4]
  print(name, len(data.x), the.labels, *[
        f"{p}:{g:.4f}:{k:.2f}:{d:.4f}:{t:.3f}"
        for p, (g, k, d, t) in res.items()], flush=True)

def eg_rlline():                       # one set: RL counterfactuals (3.11)
  sweepline({"cfrl": (cfrl, k4or8),
             "cfrl@k": (lambda d, l: cfrl(d, l, True), k4or8)})

def eg_cfsline(): sweepline(CF)        # one set: DiCE, REVISE at the.labels

def eg_rlall():  par("--rlline", the.jobs, ["--labels", str(the.labels),
                     "--rlsteps", str(the.rlsteps)], cap=24 * 3600)
def eg_cfsall(): par("--cfsline", the.jobs, ["--labels", str(the.labels)],
                     cap=4 * 3600)

def eg_cfline():                       # one set: Nudge, TabICL, DiCE...
  data = Tbl(csv(the.file))
  res = shootout(data, {"nudge": (topk, k4or8),
                        "tabicl": (tabicl, k4or8), **CF})
  name = "/".join(the.file.split("/")[-2:])[:-4]
  print(name, len(data.x), *[f"{p}:{g:.4f}:{k:.2f}:{d:.4f}:{t:.3f}"
        for p, (g, k, d, t) in res.items()], flush=True)

def eg_nsline():                       # one set: Nudge vs NSGA-III
  data = Tbl(csv(the.file))
  res = shootout(data, {"nudge": (topk, k4or8), "nsga3": (nsga3, k4or8)})
  name = "/".join(the.file.split("/")[-2:])[:-4]
  print(name, len(data.x), *[f"{p}:{g:.4f}:{k:.2f}:{d:.4f}:{t:.3f}"
        for p, (g, k, d, t) in res.items()], flush=True)

def eg_shline():                       # one set: PLANNERS, 1 line
  data = Tbl(csv(the.file))
  name = "/".join(the.file.split("/")[-2:])[:-4]
  print(name, len(data.x), *[f"{p}:{g:.4f}:{k:.2f}:{d:.4f}:{t:.3f}"
        for p, (g, k, d, t) in shootout(data).items()], flush=True)

def par(flag, jobs=4, extra=[], cap=1800):  # 62 sets, jobs at once
  import subprocess
  from concurrent.futures import ThreadPoolExecutor
  names = sets()
  env = dict(os.environ, OMP_NUM_THREADS="2", TQDM_DISABLE="1")
  def one(name):
    cmd = [sys.executable, "-B", __file__, "--file",
           f"~/gits/moot/optimize/{name}.csv", *extra, flag]
    try:
      out = subprocess.run(cmd, capture_output=True, text=True, env=env,
                           timeout=cap).stdout.strip()
      print("done", name, file=sys.stderr, flush=True)   # progress
      return out.splitlines()[-1] if out else f"{name} error"
    except subprocess.TimeoutExpired: return f"{name} timeout"
  with ThreadPoolExecutor(jobs) as pool:
    for out in pool.map(one, names): print(out, flush=True)

def eg_taball(): par("--cfline")       # TabICL, DiCE, REVISE (CPython)
def eg_nsall():  par("--nsline")       # NSGA-III (CPython)
def eg_pyall():  par("--shline")       # PLANNERS incl. SA (PyPy)
def eg_notbadall(): par("--notbadline", 8) # nudge vs notbad (PyPy)
def eg_allall():  par("--allline", 8)   # cheap planners, all rows (PyPy)
def eg_doseall(): par("--doseline", 8)  # rnd:pairs dose, all rows (PyPy)
def eg_kneepall(): par("--kneepline", 8) # rnd:pairs knee, 62 sets (PyPy)
def eg_baall():   par("--baline", 8)    # rnd:pairs before/after (PyPy)
def eg_sideall(): par("--sideline", 8)  # contrast ablation (PyPy)
def eg_stopall(): par("--stopline", 8)  # k=1..4 and stop rules (PyPy)

def cli(args):
  while args:
    k = args.pop(0).lstrip("-")
    fn = globals().get(f"test_{k}") or globals().get(f"eg_{k}")
    if fn: seed(the.seed); fn()
    elif k in the: the[k] = thing(args.pop(0))
    else: print(f"?? unknown: {k}", file=sys.stderr)

# tests ----------------------------------------------------------------

def test_the():                        # help text parsed to numbers
  print(the); assert isa(the.seed, int) and isa(the.bexp, float)

def test_csv():                        # every row as wide as the header
  rows = list(csv(the.file))
  for row in rows[:5]: print(row)
  assert all(len(row) == len(rows[0]) for row in rows)

def test_data():                       # running means == plain means
  data = Tbl(csv(the.file))
  for c in data.x + data.y: print(c)
  for c in data.cols:
    if isa(c, Num):
      vs = [r[c.at] for r in data.rows if r[c.at] != "?"]
      assert abs(c.mu - sum(vs) / len(vs)) < 1E-6

def test_sub():                        # (a+b) - b == a
  a, b, ab = Num(), Num(), Num()
  for v in range(10): a.add(ab.add(v))
  for v in range(5, 20): b.add(ab.add(v))
  c = ab.sub(b)
  assert c.n == a.n and abs(c.mu - a.mu) + abs(c.sd() - a.sd()) < 1E-9

def test_disty():                      # best rows first, worst last
  data = Tbl(csv(the.file))
  rows = sorted(data.rows, key=data.disty)
  print([c.txt for c in data.cols])
  for r in rows[:3]: print(say(data.disty(r)), r)
  print("..")
  for r in rows[-3:]: print(say(data.disty(r)), r)
  assert data.disty(rows[0]) < data.disty(rows[-1])

def test_dist():                       # distx: a metric, but d(?,?)=1
  data = Tbl(csv(the.file))
  d = data.distx
  for _ in range(1000):
    a, b, c = sample(data.rows, 3)
    if "?" not in a: assert d(a, a) == 0
    assert 1 >= d(a, b) >= 0 and abs(d(a, b) - d(b, a)) < 1E-9
    assert d(a, c) <= d(a, b) + d(b, c) + 1E-9
  print("metric ok: 1000 triangles")

def test_tree():                       # every row lands in one leaf
  data = Tbl(csv(the.file))
  rows = sample(data.rows, the.budget)
  tree = Tree(data, rows, data.disty)
  tree.show()
  leaves = [l for _, l in tree.leaves()]
  assert sum(l.ys.n for l in leaves) == len(rows)
  assert all(any(tree.leaf(r) is l for l in leaves) for r in rows)

def test_same():                       # a list is the same as itself
  xs = [random() for _ in range(50)]
  assert same(xs, xs) and not same(xs, [x + 1 for x in xs])
  r = rank({"a": xs, "b": xs, "c": [x + 1 for x in xs]}, reverse=True)
  assert r == {"c": 1, "a": 2, "b": 2}, r

def test_run():                        # 5x2, every arm on the same folds
  for arm, ws in runs(Tbl(csv(the.file)), ARMS).items():
    print(arm, f"{sum(ws)/len(ws):5.1f}", *[f"{w:.0f}" for w in ws])
    assert all(w <= 100 for w in ws)   # nothing beats the best row

def test_oracle():                     # RQ0: can we trust the rig?
  data = Tbl(csv(the.file))
  train, test = next(xval(data.rows))
  a = assess(data, train, test)
  print(f"unchanged: rho(guess,true) {a.guess:.2f}  "
        f"rho(oracle,true) {a.oracle:.2f}  oracle |err| {a.err:.3f}")
  print(f"planned:   rho(guess,oracle) {a.planned:.2f}  gain guessed "
        f"{a.promised:.3f}  by oracle {a.got:.3f}  "
        f"(no change {a.null:.3f})")
  assert a.guess > 0                       # the guesser beats a coin

def test_topk():                       # k=0 is no change; k caps changes
  data = Tbl(csv(the.file))
  train, test = next(xval(data.rows))
  plan, row = topk(data, acquireBestRest(data, train)), test[0]
  assert plan(row, 0) == row
  for k in range(1, 4):
    assert sum(a != b for a, b in zip(row, plan(row, k))) <= k
  print(*[f"k={k} {g:+.3f}" for k, g in
          zip(range(5), sweep(data, train, test, range(5)))])

def test_xtree():                      # plans change at most k columns
  data = Tbl(csv(the.file))
  train, test = next(xval(data.rows))
  lab = acquireBestRest(data, train)
  for planner in (topk, nbn, xtree):
    plan = planner(data, lab)
    for r in test[:20]:
      for k in (0, 1, 3):
        assert sum(a != b for a, b in zip(r, plan(r, k))) <= k
  print(test[0], "->", xtree(data, lab)(test[0], k4or8(data)))

def test_noleak():                     # method code: y via Labels only
  import inspect
  for f in (acquireRand, acquireBestRest, nn, best, toward, topk, nbn,
            xtree, planner, mutate, alves, randk, tabicl, xk, hybrid,
            spec, _revise, _dice, _cfrl, shared, sa, nsga3, rndnudge,
            explain, static, rndstatic, bootmap, onemap, pairmap, picks, advise, notbad,
            plan, notbadner, rndnotbad, sidemap, sided):
    assert "disty" not in inspect.getsource(f), f.__name__
  data = Tbl(csv(the.file))
  lab, caught = clone(data, data.rows[:10], Labels), False
  try: lab.d2h(data.rows[10])
  except AssertionError: caught = True
  assert caught, "y of an unlabelled row was allowed"
  print("no leaks: methods see y only via Labels")

def test_all():                        # all tests; 1-line report per crash
  keep, fails, n = dict(the), 0, 0
  for k, fn in list(globals().items()):
    if k.startswith("test_") and fn is not test_all:
      the.update(keep); seed(the.seed); n += 1
      try: fn()
      except Exception as e:
        fails += 1
        f = traceback.extract_tb(e.__traceback__)[-1]
        print(f"!! {k}: {type(e).__name__} {e} @ {f.lineno}: {f.line}")
  assert n > 0
  print(f"# {n - fails}/{n} passed"); sys.exit(fails)

if __name__ == "__main__": cli(sys.argv[1:])
