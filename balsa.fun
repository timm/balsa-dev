-- vim: set ts=2 sw=2 sts=2 et cc=75:
let help = [[
balsa: csv data, bins, decision trees, forests, active learning
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license

Base options:
  -s --seed=1234567891  random number seed (Park-Miller)
  -b --nbins=16         labels per numeric column
  -t --trees=30         trees per forest
  -C --cap=200          rows kept per class (classification)
  -R --rcap=1000        rows kept, total (regression)
  -l --leaf=2           no cut may leave fewer rows than this
  -D --maxd=30          max tree depth
  -r --rf=true          cols per cut: sqrt(|x|)

Active learning options:
  -w --warm=4           random labels to start
  -B --budget=50        labels in all
  -k --check=5          labels spent checking the top of the test set
  -P --pool=256         unlabelled rows to choose from
  -e --bexp=.5          best keeps (labelled rows)^bexp
  -p --p=2              Minkowski exponent for distx
]]
-- Style: see CONTRIBUTE.md. Its rig, balsa_eg.lua, runs it.
-- Dialect (.fun): fun{} not function..end; a block's { } not
-- then/do/end; let not local; for v in *t walks a list's values,
-- for j,v in *t adds the index, for k,v in t walks a map.
-- fun2lua.lua turns this file back into plain Lua;
-- fun.lua runs it: luajit fun.lua FILE.fun [args].
-- Sections read in exposition order: CONFIG (the help string is the
-- settings), DATA (rows arrive), LABELS (everything becomes a small
-- int, once), HOT PATH (where the milliseconds live), GROW (trees,
-- then forests), SUMMARIES (what Nums and Syms know), ACQUIRE
-- (active learning), then the utilities.
let _ENV = setmetatable({},{__index = _G or _ENV})
if setfenv { setfenv(1,_ENV) }

let floor, ceil, sqrt, abs = math.floor, math.ceil, math.sqrt, math.abs
let max, min, log, exp  = math.max, math.min, math.log, math.exp
let huge, LOG2 = math.huge, math.log(2)

-- CONFIG ----------------------------------------------------------------
-- The help string is the config: every --key=value is a default.
fun coerce(s) { return tonumber(s) or s=="true" or (s~="false" and s) }

fun settings(txt) {
  let u={}; for k,v in txt:gmatch("%-%-(%w+)=(%S+)") { u[k]=coerce(v) }
  return u }

_ENV.help, the = help, settings(help)

-- DATA ------------------------------------------------------------------
-- Csv rows arrive. The header names the columns: Uppercase first
-- letter = Num, else Sym. Last char: + or - a goal, ! the class,
-- X skip. "?" cells are unknown, in every column, everywhere.
-- (Columns summarize what they see; their add/mid/div are later,
-- in SUMMARIES. Lua binds names at call time, so order is free.)
fun new(mt,t) {  mt.__index = mt; return setmetatable(t,mt) }

COL, TBL, TREE, FOREST = {}, {}, {}, {}
NUM, SYM = new(COL,{}), new(COL,{})   -- methods missing here: see COL

-- Like the config, a cell's "true"/"false" become booleans (no
-- Num column anywhere in moot holds one; Syms count any value).
fun thing(v) {  return coerce(v:match("^%s*(.-)%s*$")) }

fun csv(file) {
  let u,s = {}
  file = file:gsub("^~",os.getenv("HOME"))
  for line in io.lines(file) {
    s = line:gsub("\r",""):match("^%s*(.-)%s*$")
    if s ~= "" { push(u,map((s .. ","):gmatch("(.-),"),thing)) }}
  return u }

fun Col(  txt,at) {
  txt, at = txt or "N", at or 0
  return (txt:match("^%u") and Num or Sym)(txt,at) }

-- A numeric column, or a numeric target. Its labels are bin
-- boundaries. Name ends in "-": a goal to minimize.
fun Num(txt,at) {
  return new(NUM,{at=at, txt=txt, n=0, isnum=true, all=0, squares=0,
                  goal=txt:sub(-1) == "-" and 0 or 1}) }

-- A symbolic column, or a classifier's target. Its labels are its
-- commonest values.
fun Sym(txt,at) {  return new(SYM,{at=at, txt=txt, n=0, has={}}) }

let GOAL = {["+"]=true, ["-"]=true, ["!"]=true}  -- a name's last char

fun Cols(names) {
  let all,x,y,klass,col,s = {}, {}, {}, nil
  for at, txt in *names { all[at] = Col(txt,at) }
  for j = #all, 1, -1 {
    col = all[j]
    s = col.txt:sub(-1)
    if s == "!" { klass = col }
    if s ~= "X" { push(GOAL[s] and y or x,col) }}
  return {names=names, all=all, x=x, y=y, klass=klass}}

fun Tbl(rows) {
  let i = new(TBL,{cols=Cols(rows[1]), rows={}})
  for j = #rows, 2, -1 { push(i.rows,rows[j]) }
  for col in *i.cols.all {
    for row in *i.rows { col:add(row[col.at]) }}
  i:labelall()
  return i }

-- Add (inc=1) or remove (inc=-1) one row.
fun TBL.add(i,row,  inc) {
  inc = inc or 1
  if inc > 0 { push(i.rows,row)
  } else { for at, r in *i.rows {
             if r == row { table.remove(i.rows,at); break }}}
  for col in *i.cols.all { col:add(row[col.at],inc) }
  return row }

-- LABELS ----------------------------------------------------------------
-- A row IS its csv cells (numeric indexes), plus one named field:
-- labels, its label per labelled column. ONE convention, set once
-- at load: every counted thing is a small int -- x cells get bin #s
-- (Syms: the nbins-1 commonest values, plus one bin for the rest;
-- Nums: borders 1..nbins), class cells get 1..nk, and "?" is -1,
-- everywhere. Each col's legend is its .labels. So, after load, the
-- hot loops only ever walk arrays by small ints: a row's bin indexes
-- the summary pool (COL.bins), and its class indexes class counts.
fun bisect(t,v,  le) {
  let lo,hi,mid,below = 1, #t + 1
  while lo < hi {
    mid = floor((lo + hi) / 2)
    below = le and t[mid] <= v or (not le and t[mid] < v)
    if below { lo = mid + 1 } else { hi = mid }}
  return lo - 1 }

fun keys_by_count(counts,  n) {
  let u = {}
  for k in counts { push(u,k) }
  u = keysort(u,fun(k) { return -counts[k] },true)
  for j = #u, (n or #u) + 1, -1 { u[j] = nil }
  return u }

fun NUM.labels_for(i,n,rows) {
  let u,vs,v,last = {}, {}
  for row in *rows {
    v = row[i.at]
    if v ~= "?" { push(vs,v) }}
  if #vs == 0 { return u }
  sort(vs)
  for j = 0, n - 1 {
    v = vs[1 + floor(j * #vs / n)]
    if v ~= last { last = push(u,v) }}
  return u }

fun SYM.labels_for(i,n) {  return keys_by_count(i.has,n and n - 1) }

fun NUM.label(i,v) {  return max(1,bisect(i.labels,v,true)) }

fun SYM.label(i,v) {
  for j, label in *i.labels { if label == v { return j }}
  return #i.labels + 1 }

fun tolabel(col,v) {  return v == "?" and -1 or col:label(v) }

fun TBL.labelcols(i) {
  let klass,cols = i.cols.klass, {}
  for j, col in *i.cols.x {
    col.labels = col:labels_for(the.nbins,i.rows)
    cols[j] = col }
  i.nk = 0
  if klass and not klass.isnum {
    klass.labels = klass:labels_for()
    push(cols,klass)
    i.nk = #klass.labels }
  return cols }

fun TBL.labelall(i) {
  let cols = i:labelcols()
  for row in *i.rows {
    row.labels = {}
    for col in *cols {
      row.labels[col.at] = tolabel(col,row[col.at]) }}}

-- HOT PATH --------------------------------------------------------------
-- Where the milliseconds live. Every trick here kept its job by
-- measurement; the receipts are in the comments.

-- Fill bins, per label of this column, with summaries of its rows'
-- targets; return two empty spares (seen, rest). Summaries are reset
-- and reused, never rebuilt: millions are needed, and fresh tables
-- here ran 3.6 times slower (abalone.csv, luajit, 2026-12-03). One
-- extra bin holds symbols outside the retained labels.
fun COL.bins(i,rows,targets,mk,bins) {
  let last,b = #i.labels
  for j = 1, last + 3 {
    if bins[j] { bins[j]:reset() } else { bins[j] = mk() }}
  for j, row in *rows {
    b = row.labels[i.at]
    if b > 0 { bins[b]:add(targets[j]) }}
  return bins[last+2], bins[last+3] }

-- Totals add and subtract exactly; folding mean/sd instead ran
-- 20% slower on plain-lua regression (abalone, 2026-12-02).
fun NUM.fold(i,num,inc,u) {
  u.n       = i.n + inc * num.n
  u.all     = i.all + inc * num.all
  u.squares = i.squares + inc * num.squares
  if u.n <= 0 { u:reset() }
  return u }

-- A Sym is also the target of a classifier, counting class labels
-- (integer adds, so any key order is exact). A dedicated dense-array
-- class here ran a third faster on classification (adult.csv,
-- luajit, 2026-12-03) and 33 lines longer; less is more (git: Ys).
fun SYM.fold(i,sym,inc,u) {
  if u ~= i {
    u:reset()
    for v, c in i.has { u.has[v] = c }}
  for v, c in sym.has {
    u.has[v] = (u.has[v] or 0) + inc * c }
  u.n = i.n + inc * sym.n
  return u }

-- The resets exist for the pool: without them, COL.bins allocates.
fun NUM.reset(i) {  i.n, i.all, i.squares = 0, 0, 0 }

fun SYM.reset(i) {
  for v in i.has { i.has[v] = nil }
  i.n = 0 }

fun NUM.split_bin(i,bin,seen,rest) {
  -- Move this bin from the right side to the left. Re-summarizing
  -- both sides per cut instead would be O(bins^2), not O(bins).
  return seen:fold(bin,1,seen), rest:fold(bin,-1,rest) }

fun SYM.split_bin(i,bin,tmp,total) { return bin, total:fold(bin,-1,tmp) }
  -- This bin against all the others; a Sym has no use for seen.

fun xpect(a,b) {  return (a.n*a:div()+b.n*b:div()) / (a.n+b.n+1e-32) }
   -- size-weighted; score cuts mustlower; change this, change every tree

-- This column's best legal cut: its bin and score, else nil.
-- One pass over rows, then a sweep over bins: scoring each cut by
-- re-reading rows instead would cost |bins| more scans per column.
fun COL.cuts(i,rows,targets,mk,bins,leaf) {
  let seen,rest,bin,score,left,right,s
  seen, rest = i:bins(rows,targets,mk,bins)
  for b = 1, #i.labels + 1 { rest:fold(bins[b],1,rest) }
  -- Numeric cuts shrink rest. Symbolic cuts use it as a fixed total.
  for b = 1, #i.labels {
    left, right = i:split_bin(bins[b],seen,rest)
    if leaf <= min(left.n,right.n) {
      s = xpect(left,right)
      if score == nil or s < score { bin, score = b, s }}}
  return bin, score }

fun COL.goes_left(i,v,row) {  -- duplicated, inlined, in
  let b = row.labels[i.at]     -- TREE.leaf_of: 6% faster there
  return b < 0 or (i.isnum and b <= v or b == v) }

fun TREE.leaf_of(i,row) {
  let labels,l = row.labels     -- goes_left, inlined: no calls per node
  while i.yes {
    l = labels[i.at]
    if l < 0 { i = i.yes
    } elseif i.isnum { i = l <= i.v and i.yes or i.no
    } else { i = l == i.v and i.yes or i.no }}
  return i }

-- GROW ------------------------------------------------------------------
-- The hot path ends here: what follows runs once per node or per
-- row, not once per bin, and none of it ever needed a trick.
-- Cut on the best column, send rows left or right, recurse; then
-- many trees, each on a random half of (capped) rows, vote.
fun COL.split(i,v,rows) {
  let yes,no = {}, {}
  for row in *rows {
    push(i:goes_left(v,row) and yes or no,row) }
  return yes, no }

fun best_cut(xcols,rows,targets,mk,bins,m,leaf) {
  let best,bin,score,b,s
  for col in *pick(xcols,m) {
    b, s = col:cuts(rows,targets,mk,bins,leaf)
    if b and (score == nil or s < score) {
      best, bin, score = col, b, s }}
  return best, bin }

fun Tree(rows,y,xcols,mk,m,leaf,maxd,  bins,lvl) {
  let targets,i,col,v,yes,no = map(rows,y)
  bins, lvl, i = bins or {}, lvl or 0, new(TREE,{ys=mk()})
  if lvl < maxd {
    col, v = best_cut(xcols,rows,targets,mk,bins,m,leaf) }
  if col {
    yes, no = col:split(v,rows)
    if min(#yes,#no) >= max(1,leaf) {
      i.col, i.v = col, v
      i.at, i.isnum = col.at, col.isnum   -- copies, for leaf_of's walk
      i.yes = Tree(yes,y,xcols,mk,m,leaf,maxd,bins,lvl + 1)
      i.no  = Tree(no,y,xcols,mk,m,leaf,maxd,bins,lvl + 1) }}
  for v in *targets { i.ys:add(v) }
  return i }

-- At most n random training rows per class (regression: in all):
-- a budget, not a split. More rows bought no accuracy (see paper).
fun capped(rows,y,n,  nk) {
  let u,counts,b = {}, {}
  if not nk { return pick(rows,n) }
  for row in *shuffle(rows) {
    b = y(row)
    counts[b] = (counts[b] or 0) + 1
    if counts[b] <= n { push(u,row) }}
  return u }

fun Forest(tb,rows,y,  mk) {
  -- bins: scratch summaries, shared by all this forest's trees.
  let xcols,i,bins,nk,m,cap,sample = tb.cols.x, new(FOREST,{}), {}
  nk = not mk and tb.nk                 -- no mk: classification
  i.nk, mk = nk, mk or Sym
  m = the.rf and nk and ceil(sqrt(#xcols)) or nil
  cap = nk and the.cap or the.rcap
  if cap ~= 0 { rows = capped(rows,y,cap,nk) }
  for j = 1, the.trees {
    sample = the.trees == 1 and rows or pick(rows,floor(#rows / 2))
    i[j] = Tree(sample,y,xcols,mk,m,the.leaf,the.maxd,bins) }
  return i }

fun FOREST.vote(i,row) {
  let u,w,ys = {}, #i
  for tree in *i {
    ys = tree:leaf_of(row).ys
    for j = 1, i.nk {
      u[j] = (u[j] or 0) + ((ys.has[j] or 0) / ys.n / w) }}
  return u }

fun FOREST.votes(i,rows,y) {
  return map(rows,fun(row) {
    return {y(row), i:vote(row)}}) }

fun FOREST.predict(i,row) {
  let s = 0
  for tree in *i { s = s + tree:leaf_of(row).ys:mid() }
  return s / #i }

-- SUMMARIES -------------------------------------------------------------
-- What a Num knows (count, sum, sum of squares: totals add and
-- subtract exactly; mean and spread are derived), and what a Sym
-- knows (counts per value).
fun NUM.add(i,v,  inc) {
  if v == "?" { return }
  inc = inc or 1
  i.n = i.n + inc
  if i.n <= 0 { return i:reset() }     -- removed all
  i.all     = i.all + inc * v
  i.squares = i.squares + inc * v * v }

fun SYM.add(i,v,  inc) {
  if v == "?" { return }
  inc = inc or 1
  i.n = i.n + inc
  i.has[v] = (i.has[v] or 0) + inc }

fun NUM.mid(i) {  return i.n > 0 and i.all / i.n or 0 }

fun SYM.mid(i) {                         -- mode; ties go to the name
  let best,most = nil, -1
  for v, c in i.has {
    if c > most or (c == most and tostring(v) < tostring(best)) {
      best, most = v, c }}
  return best }

fun NUM.div(i) {
  return i.n<2 and 0 or sqrt(max(0,i.squares - i.all*i.all/i.n)/(i.n-1)) }

fun SYM.div(i) {              -- sorted: same float sum on every lua
  let e,p = 0
  for k in *keys_by_count(i.has) {
    if i.has[k] > 0 {
      p = i.has[k] / i.n
      e = e - p * log(p) }}
  return e / LOG2 }

fun NUM.norm(i,v) {
  let z = (v - i:mid()) / (i:div() + 1e-32)
  z = max(-3,min(3,z))
  return 1 / (1 + exp(-1.7 * z)) }

-- ACQUIRE ---------------------------------------------------------------
-- Spend a label budget to find a good row: label the.warm random rows,
-- then, until the.budget, the unlabelled row nearest best and furthest
-- from rest. Best keeps the top (labelled)^the.bexp rows by y.
fun gap(col,a,z) {                       -- 0..1 in one column; ? far
  if a == "?" and z == "?" { return 1 }
  if not col.isnum { return a ~= z and 1 or 0 }
  a = a ~= "?" and col:norm(a) or (col:norm(z) < .5 and 1 or 0)
  z = z ~= "?" and col:norm(z) or (a < .5 and 1 or 0)
  return abs(a - z) }

fun distx(tb,row,point) {                -- Minkowski over tb's x cols
  let d,n = 0, 0
  for col in *tb.cols.x {
    d = d + gap(col,row[col.at],point[col.at]) ^ the.p
    n = n + 1 }
  return (d / max(n,1)) ^ (1 / the.p) }

fun TBL.disty(i,row) {
  let d,n,v = 0, 0
  for col in *i.cols.y {
    v = row[col.at]
    if v ~= "?" {
      d = d + ((col:norm(v) - col.goal) ^ 2)
      n = n + 1 }}
  return (d / max(n,1)) ^ 0.5 }

fun TBL.mids(i) {                        -- centroid, a fake row
  let u = {}
  for col in *i.cols.all { u[col.at] = col:mid() }
  return u }

fun ask(both,best,rest,row,y) {       -- label row; best keeps top
  both:add(best:add(row))
  while #best.rows > floor((#both.rows) ^ the.bexp) {
    best:add(rest:add(most(best.rows,y)),-1) }}

-- The pool, re-sorted so the most promising row (nearest best,
-- furthest from rest) sits last, where pop takes it.
fun ranked(pool,both,best,rest) {
  let bm,rm = best:mids(), rest:mids()
  return keysort(pool,fun(r) {
    return distx(both,r,rm) - distx(both,r,bm) }) }

fun acquire(tb,rows,y,warm,budget,smart) {
  let pool,names,both,best,rest
  pool  = pick(rows,the.pool)     -- train rows only: never the hold-out
  names = tb.cols.names
  both, best, rest = Tbl({names}), Tbl({names}), Tbl({names})
  for _ = 1, warm {
    ask(both,best,rest,pop(pool),y) }
  while #both.rows < budget and #pool > 0 {
    if smart { pool = ranked(pool,both,best,rest) }
    ask(both,best,rest,pop(pool),y) }
  return both, best, rest }

-- A key over test rows: the disty of the nearest labelled row.
fun byKnn(tb,both) {
  let xy = map(both.rows,fun(r) { return {r, tb:disty(r)}})
  return fun(r) {
    let bd,by,d = huge
    for p in *xy {
      d = distx(both,r,p[1])
      if d < bd or (d == bd and p[2] < by) { bd, by = d, p[2] }}
    return by }}

-- Utilities -------------------------------------------------------------
-- Random numbers (Park-Miller: one seed, one answer, any interpreter).
-- Rand(seed) is a private generator; rand is the shared one.
fun Rand(seed) {
  return fun(  n) {
    seed = (16807 * seed) % 2147483647
    return 1 + floor((n or 1) * seed / 2147483647) }}

let seed = Rand(the.seed)

fun srand(n) {  seed = Rand(n) }

fun rand(  n) {  return seed(n) }

fun shuffle(t) {
  let u,k = {t[1]}
  for j = 2, #t {
    k = rand(j)
    u[j] = u[k]
    u[k] = t[j] }
  return u }

-- n (default: all) of t, shuffled: a Fisher-Yates that stops once
-- enough things have been swapped down into the first n slots.
fun pick(t,  n) {
  let u,k = {}
  for j, x in *t { u[j] = x }
  n = n and n < #u and n or #u
  for j = 1, n {
    k = j - 1 + rand(#u - j + 1)
    u[j], u[k] = u[k], u[j] }
  for j = #u, n + 1, -1 { u[j] = nil }
  return u }

-- Lists.
fun push(t,x) { t[1+#t]=x; return x }

fun pop(t) { return table.remove(t) }

-- Over a list, or an iterator like gmatch. fn(v)=nil adds
-- nothing, so map is also select and reject.
fun map(t,fn) {
  let u = {}
  if type(t) == "function" { for v in (t) { u[1+#u] = fn(v) } 
  } else                   { for v in *t { u[1+#u] = fn(v)  }}
  return u }

-- table.sort returns nothing; sort returns the (sorted) table.
fun sort(t,fn) {  table.sort(t,fn); return t }

-- A copy of t, sorted ascending on fn(item); each item keyed once.
-- tiesort: equal keys go in name order. Only for items that print
-- the same every run (strings, numbers); a table prints its address.
fun keysort(t,fn,  tiesort) {
  let key,u = {}, {}
  for j, v in *t {
    key[v] = fn(v)
    u[j] = v }
  return sort(u,fun(a,b) {
    if tiesort and key[a] == key[b] { return tostring(a) < tostring(b) }
    return key[a] < key[b] }) }

-- The x in t with the biggest fn(x).
fun most(t,fn) {
  let u,best,s
  for x in *t {
    s = fn(x)
    if best == nil or s > best { u, best = x, s }}
  return u }

return _ENV
