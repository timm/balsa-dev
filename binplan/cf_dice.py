#!/usr/bin/env -S python3 -B
# vim: set ts=2 sw=2 sts=2 et cc=75:
"""
cf_dice: DiCE (random method) over a best-vs-rest random forest
trained on the labels. One row at a time. Needs dice_ml, sklearn.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
"""
from cf import *

def _dice(data, lab):
  import io, warnings, dice_ml, pandas as pd
  from contextlib import redirect_stdout
  from sklearn.compose import ColumnTransformer
  from sklearn.ensemble import RandomForestClassifier
  from sklearn.pipeline import Pipeline
  from sklearn.preprocessing import OneHotEncoder
  warnings.filterwarnings("ignore")
  sp = spec(data, lab.train)
  cat = [c.txt for c, a, b in sp if b is None]
  def df(rows):
    return pd.DataFrame({c.txt: [(c.mid() if r[c.at] == "?" else
                                  r[c.at]) if b is not None else
                                 str(r[c.at]) for r in rows]
                         for c, a, b in sp})
  pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"),
                            cat)], remainder="passthrough")
  m = Pipeline([("p", pre), ("f", RandomForestClassifier(
                  random_state=the.seed))]).fit(df(lab.rows),
                                                goods(data, lab))
  feats = {c.txt: ([a, b] if b is not None else a) for c, a, b in sp}
  d = dice_ml.Data(features=feats, outcome_name="_best",
                   continuous_features_precision={})
  exp = dice_ml.Dice(d, dice_ml.Model(model=m, backend="sklearn"),
                     method="random")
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
  memo = {}                            # no prep: DiCE goes row by row
  def plan(row, k):
    if id(row) not in memo: memo[id(row)] = one(row)
    return memo[id(row)]
  return plan

dice = shared(_dice)
