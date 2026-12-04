-- vim: set ts=2 sw=2 sts=2 et cc=75:
let help = [[
planner: what to change in a row, to make it better
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license

Planner options:
  -K --kmax=4           most attributes one plan may change
  -d --depth=4          tree arm: max depth
  -E --eval=20          worse-half test rows planned for, per fold
  -N --rows=1024        rows kept per data set
  -T --top=5            stability: top-n columns compared
  -S --swaps=256        random swaps per fold, for the heat map
  -L --list=0           n > 0: print each set's top-n ranges, then stop
]]
-- rand:1nn labels the.budget random train rows; 1nn guesses every
-- other train row's d2h. From those guesses, each arm proposes up to
-- kmax attribute changes to a test row. A changed row is not in the
-- table, so its d2h is the true d2h of its nearest OTHER test row
-- (the oracle). delta = old d2h - new d2h: positive is better.
--   null  no change: the oracle's own noise
--   rand  k random bins          conf  top k by b/(b+r)
--   plan  top k by b^2/(b+r)     copy  k cells of the nearest good label
--   tree  branch delta, on a tree grown on the guesses
--   ceil  jump to the best test row: the room there is
-- Style: see CONTRIBUTE.md. planner_png.fun runs it, draws it.
let fun2lua = require "fun2lua"
let balsa = fun2lua.chunk(package.searchpath("balsa",
                (package.path:gsub("%.lua",".fun"))))()
let _ENV = setmetatable({},{__index = balsa})
if setfenv { setfenv(1,_ENV) }

let floor, min, max, abs = math.floor, math.min, math.max, math.abs
let huge = math.huge

_ENV.help = balsa.help .. "\n" .. help
for k, v in pairs(settings(help)) { the[k] = v }

-- -x val sets the option whose short flag is -x (either help string);
-- every other argument comes back, in order.
fun cli(args) {
  let short,u,j,key = {}, {}, 1
  for s, k in (_ENV.help):gmatch("(%-%a)%s+%-%-(%w+)=") { short[s] = k }
  while j <= #args {
    key = short[args[j]]
    if key { the[key] = coerce(args[j + 1]); j = j + 2
    } else { push(u,args[j]); j = j + 1 }}
  return u }

-- SCORES ----------------------------------------------------------------
-- Per x column and bin: b = share of best rows in that bin, r = share
-- of rest. conf = b/(b+r) loves rare bins (one best row, no rest: 1);
-- plan = b^2/(b+r) also wants support. Each bin with train rows keeps
-- a value to move a row to: its middle one.
fun middle(vs,isnum) {
  sort(vs,not isnum and fun(a,b) { return tostring(a) < tostring(b) }
          or nil)
  return vs[floor((#vs + 1) / 2)] }

fun Scores(tb,train,guess) {
  let sorted,nbest,s,cell,b,bf,rf
  sorted, s = keysort(train,guess), {}
  nbest = floor((#sorted) ^ the.bexp)
  for col in *tb.cols.x { s[col.at] = {} }
  for j, row in *sorted {
    for col in *tb.cols.x {
      b = row.labels[col.at]
      if b > 0 {
        cell = s[col.at][b] or {col=col, b=b, best=0, rest=0, vs={}}
        s[col.at][b] = cell
        if j <= nbest { cell.best = cell.best + 1
        } else { cell.rest = cell.rest + 1 }
        push(cell.vs,row[col.at]) }}}
  for col in *tb.cols.x {
    for b = 1, #col.labels + 1 {
      cell = s[col.at][b]
      if cell {
        bf = cell.best / nbest
        rf = cell.rest / max(1,#sorted - nbest)
        cell.conf = bf / (bf + rf + 1e-32)
        cell.plan = bf * bf / (bf + rf + 1e-32)
        cell.good = bf > rf
        cell.v = middle(cell.vs,col.isnum) }}}
  return s }

-- Good bins (b > r), best first on key; ties go to column, then bin.
fun ranges(s,tb,key) {
  let u = {}
  for col in *tb.cols.x {
    for b = 1, #col.labels + 1 {
      if s[col.at][b] and s[col.at][b].good { push(u,s[col.at][b]) }}}
  return sort(u,fun(x,y) {
    if x[key] ~= y[key] { return x[key] > y[key] }
    if x.col.at ~= y.col.at { return x.col.at < y.col.at }
    return x.b < y.b }) }

-- ARMS ------------------------------------------------------------------
-- Each arm turns a row into at most k changes {col,b,v}, most
-- important first, so a plan for k-1 is a prefix of the plan for k.
fun from_ranges(row,rs,k) {           -- top bins, one per column
  let u,used = {}, {}
  for rg in *rs {
    if #u >= k { break }
    if not used[rg.col.at] and row.labels[rg.col.at] ~= rg.b {
      used[rg.col.at] = true
      push(u,{col=rg.col, b=rg.b, v=rg.v}) }}
  return u }

fun from_rand(row,s,tb,k) {           -- random columns, random bins
  let u,bins,c = {}
  for col in *pick(tb.cols.x) {
    if #u >= k { break }
    bins = {}
    for b = 1, #col.labels + 1 {
      if s[col.at][b] and b ~= row.labels[col.at] {
        push(bins,s[col.at][b]) }}
    if #bins > 0 {
      c = bins[rand(#bins)]
      push(u,{col=col, b=c.b, v=c.v}) }}
  return u }

-- Copy cells of the nearest good labelled row, biggest gaps first.
fun from_copy(row,goods,tb,k) {
  let u,near,cols = {}
  near = most(goods,fun(g) { return -distx(tb,row,g) })
  cols = keysort(tb.cols.x,fun(col) {
    return -gap(col,row[col.at],near[col.at]) })
  for col in *cols {
    if #u >= k { break }
    if near[col.at] ~= "?" and gap(col,row[col.at],near[col.at]) > 0 {
      push(u,{col=col, b=near.labels[col.at], v=near[col.at]}) }}
  return u }

-- Tree arm. A path is its leaf plus the conditions to get there; a
-- bin b fits a condition if it goes the way the condition says.
fun paths(tree,  conds,out) {
  let yes,no = {}, {}
  conds, out = conds or {}, out or {}
  if not tree.yes { push(out,{leaf=tree, conds=conds}); return out }
  for j, c in *conds { yes[j] = c; no[j] = c }
  push(yes,{col=tree.col, v=tree.v, yes=true})
  push(no, {col=tree.col, v=tree.v, yes=false})
  paths(tree.yes,yes,out)
  return paths(tree.no,no,out) }

fun fits(conds,col,b) {
  let left
  for c in *conds {
    if c.col == col {
      left = b < 0 or (col.isnum and b <= c.v or b == c.v)
      if left ~= c.yes { return false }}}
  return true }

fun violated(row,conds) {             -- columns, in path order
  let u,seen = {}, {}
  for c in *conds {
    if not seen[c.col] and not fits(conds,c.col,row.labels[c.col.at]) {
      push(u,c.col) }
    seen[c.col] = true }
  return u }

fun closest(s,col,b0,conds) {         -- fitting bin nearest to b0
  let out,d
  for b = 1, #col.labels + 1 {
    if s[col.at][b] and fits(conds,col,b)
       and (not out or abs(b - b0) < d) {
      out, d = s[col.at][b], abs(b - b0) }}
  return out }

-- Go to the better leaf (lower mean guess) needing fewest changed
-- columns; ties go to the better leaf.
fun from_tree(row,leaves,s,k) {
  let here,want,cost,bad,u,c = nil, nil, huge, nil, {}
  for p in *leaves {
    if #violated(row,p.conds) == 0 { here = p }}
  for p in *leaves {
    if p.leaf.ys:mid() < here.leaf.ys:mid() {
      bad = #violated(row,p.conds)
      if bad < cost or (bad == cost and
                        p.leaf.ys:mid() < want.leaf.ys:mid()) {
        want, cost = p, bad }}}
  if want {
    for col in *violated(row,want.conds) {
      if #u >= k { break }
      c = closest(s,col,row.labels[col.at],want.conds)
      if c { push(u,{col=col, b=c.b, v=c.v}) }}}
  return u }

-- ORACLE ----------------------------------------------------------------
-- The first k changes, made to a copy of row.
fun apply(row,changes,k) {
  let u = {}
  for j, v in *row { u[j] = v }
  for j = 1, min(k,#changes) { u[changes[j].col.at] = changes[j].v }
  return u }

fun oracle(tb,test,row,new) {         -- nearest test row, not row
  let bd,best,d = huge
  for t in *test {
    if t ~= row {
      d = distx(tb,new,t)
      if d < bd { bd, best = d, t }}}
  return best }

-- How much a plan's first k changes raise the summed bin score.
fun gain(s,row,changes,k,key) {
  let g,c,old,new = 0
  for j = 1, min(k,#changes) {
    c = changes[j]
    old = s[c.col.at][row.labels[c.col.at]]
    new = s[c.col.at][c.b]
    g = g + (new and new[key] or 0) - (old and old[key] or 0) }
  return g }

-- STABILITY -------------------------------------------------------------
-- The first n distinct columns a method would advise on.
fun firsts(cols,n) {
  let u,seen = {}, {}
  for col in *cols {
    if #u < n and not seen[col] { seen[col] = true; push(u,col.at) }}
  return u }

fun splits(tree) {                    -- columns cut on, top down
  let q,u,j = {tree}, {}, 1
  while j <= #q {
    if q[j].yes { push(u,q[j].col); push(q,q[j].yes); push(q,q[j].no) }
    j = j + 1 }
  return u }

fun cols_of(rs) {  return map(rs,fun(rg) { return rg.col }) }

-- RIG -------------------------------------------------------------------
-- One data set, 5x2 folds. Returns delta[arm][k] (lists; null and
-- ceil at k=0), dose (one {conf gain, plan gain, delta} per changed
-- row) and tops[method] (each fold's first columns).
ARMS  = {"null","rand","conf","plan","copy","tree","ceil"}
PLANS = {"rand","conf","plan","copy","tree"}

fun study(file) {
  let tb,rows,out,u,train,test
  tb = Tbl(csv(file))
  out = {delta={}, dose={}, heat={}, tops={plan={}, conf={}, tree={}}}
  for arm in *ARMS {
    out.delta[arm] = {}
    for k = 0, the.kmax { out.delta[arm][k] = {} }}
  srand(the.seed)
  rows = pick(tb.rows,the.rows)
  for _ = 1, 5 {
    u = shuffle(rows)
    for kf = 0, 1 {
      train, test = {}, {}
      for j, row in *u { push(j % 2 == kf and test or train,row) }
      fold(tb,train,test,out) }}
  return out }

fun fold(tb,train,test,out) {
  let y,labelled,both,knn,g,guess,goods,s,rs,tree,leaves,sorted
  y = fun(r) { return tb:disty(r) }
  labelled = pick(train,the.budget)
  both = Tbl({tb.cols.names})
  for r in *labelled { both:add(r) }
  knn, g = byKnn(tb,both), {}
  for r in *train { g[r] = knn(r) }
  guess = fun(r) { return g[r] }
  goods = keysort(labelled,y)
  for j = #goods, floor((#goods) ^ the.bexp) + 1, -1 { goods[j] = nil }
  s = Scores(tb,train,guess)
  rs = {conf=ranges(s,tb,"conf"), plan=ranges(s,tb,"plan")}
  tree = Tree(train,guess,tb.cols.x,Col,nil,the.leaf,the.depth)
  leaves = paths(tree)
  push(out.tops.conf,firsts(cols_of(rs.conf),the.top))
  push(out.tops.plan,firsts(cols_of(rs.plan),the.top))
  push(out.tops.tree,firsts(splits(tree),the.top))
  sorted = keysort(test,y)
  let worse = {}
  for j = floor(#sorted / 2) + 1, #sorted { push(worse,sorted[j]) }
  for row in *pick(worse,the.eval) {
    trial(tb,test,row,y,y(sorted[1]),out,
          {rand=from_rand(row,s,tb,the.kmax),
           conf=from_ranges(row,rs.conf,the.kmax),
           plan=from_ranges(row,rs.plan,the.kmax),
           copy=from_copy(row,goods,tb,the.kmax),
           tree=from_tree(row,leaves,s,the.kmax)},s) }
  swaps(tb,test,worse,y,s,out) }

-- Heat map: random rows, random k, random bins (better or worse).
-- One {k, mean conf gain per changed attribute, delta} per swap.
fun swaps(tb,test,worse,y,s,out) {
  let row,k,ch
  for _ = 1, the.swaps {
    row, k = worse[rand(#worse)], rand(the.kmax)
    ch = from_rand(row,s,tb,k)
    if #ch == k {
      push(out.heat,{k, gain(s,row,ch,k,"conf") / k,
                     y(row) - y(oracle(tb,test,row,apply(row,ch,k))),
                     gain(s,row,ch,k,"plan") / k}) }}}

-- A bin as text: "Volume in [97,120)", "origin = 3".
fun show(rg) {
  let col,b,lo,hi = rg.col, rg.b
  if not col.isnum {
    return col.txt .. " = " .. tostring(col.labels[b] or "other") }
  lo, hi = col.labels[b], col.labels[b + 1]
  return string.format("%s in [%s,%s)",col.txt,b == 1 and "-inf" or lo,
                       hi or "inf") }

-- One set's good ranges, from one rand:1nn labelling of all its rows.
fun ranked_ranges(file,key) {
  let tb,both,knn,g
  tb = Tbl(csv(file))
  srand(the.seed)
  both = Tbl({tb.cols.names})
  for r in *pick(tb.rows,the.budget) { both:add(r) }
  knn, g = byKnn(tb,both), {}
  for r in *tb.rows { g[r] = knn(r) }
  return ranges(Scores(tb,tb.rows,fun(r) { return g[r] }),tb,key) }

fun trial(tb,test,row,y,lo,out,plans,s) {
  let d,ch,y0 = nil, nil, y(row)
  push(out.delta.null[0],y0 - y(oracle(tb,test,row,row)))
  push(out.delta.ceil[0],y0 - lo)
  for arm in *PLANS {
    ch = plans[arm]
    for k = 1, the.kmax {
      d = y0 - y(oracle(tb,test,row,apply(row,ch,k)))
      push(out.delta[arm][k],d)
      if k <= #ch {
        push(out.dose,{gain(s,row,ch,k,"conf"),
                       gain(s,row,ch,k,"plan"), d}) }}}}

return _ENV
