#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
cf_rl: reinforcement learning. Alibi's CounterfactualRLTabular
(Samoilescu et al. 2021). A DDPG actor learns, in an autoencoder's
latent space, the change that makes a best/rest random forest
(trained on the labels only) say "best". The autoencoder and the
actor's practice use train x. Needs alibi, torch, sklearn.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
"""
from cf import *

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
  rf = RandomForestClassifier(random_state=the.seed).fit(
         A(lab.rows), goods(data, lab))
  # the autoencoder, on train x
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
  # the actor
  ex = CounterfactualRLTabular(
         predictor=rf.predict_proba, encoder=ae.encoder,
         decoder=ae.decoder, latent_dim=15, encoder_preprocessor=pre,
         decoder_inv_preprocessor=inv, coeff_sparsity=.5,
         coeff_consistency=.5, category_map=cmap, feature_names=names,
         backend="pytorch", train_steps=the.rlsteps,
         batch_size=min(100, len(X)),
         seed=the.seed, num_workers=0)
  quiet(lambda: ex.fit(X=X))
  def prep(rows, k, memo):             # one batch per fold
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
  return memoized(prep)

cfrl = shared(_cfrl)
