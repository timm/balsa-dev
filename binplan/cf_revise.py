#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
cf_revise: REVISE (CARLA layout). A VAE on train x; a best-vs-rest
classifier on the labels; per row, Adam in latent space toward
"best", penalised by distance. Needs torch.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
"""
from cf import *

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
  def mlp(*ws):                        # CARLA layout: Linear,BN,ReLU...
    ls = []
    for a, b in zip(ws, ws[1:]):
      ls += [nn.Linear(a, b), nn.BatchNorm1d(b), nn.ReLU()]
    return nn.Sequential(*ls)
  # the VAE [d,64,32,8]
  enc_, dec_ = mlp(d, 64, 32), mlp(8, 32, 64)
  mu_e = nn.Sequential(enc_, nn.Linear(32, 8))
  lv_e = nn.Sequential(enc_, nn.Linear(32, 8))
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
  # the classifier: CARLA's ann
  Y = torch.tensor([[float(g)] for g in goods(data, lab)])
  clf = nn.Sequential(nn.Linear(d, 18), nn.ReLU(), nn.Linear(18, 9),
                      nn.ReLU(), nn.Linear(9, 3), nn.ReLU(),
                      nn.Linear(3, 1), nn.Sigmoid())
  opt = torch.optim.Adam(clf.parameters(), lr=1e-2)
  XL = T(lab.rows)
  for _ in range(500):
    loss = nn.functional.binary_cross_entropy(clf(XL), Y)
    opt.zero_grad(); loss.backward(); opt.step()
  for m in (mu_e, lv_e, mu_d, clf): m.eval()
  for p in ps + list(clf.parameters()): p.requires_grad_(False)
  def prep(rows, k, memo):             # all rows at once: Adam is per-cell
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
  return memoized(prep)

revise = shared(_revise)
