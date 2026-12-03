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
let _ENV = setmetatable({},{__index = _G or _ENV})
if setfenv { setfenv(1,_ENV) }

let floor, ceil, sqrt = math.floor, math.ceil, math.sqrt
let max,min,log,LOG2 = math.max, math.min, math.log, math.log(2)
let abs = math.abs

fun new(mt,t) {  mt.__index = mt; return setmetatable(t,mt) }

-- Config: every --key=value in the help string is a default.
fun coerce(s) {
  return tonumber(s) or s=="true" or (s~="false" and s) }

fun settings(txt) {
  let out = {}
  for k, v in txt:gmatch("%-%-(%w+)=(%S+)") { out[k] = coerce(v) }
  return out }

_ENV.help, the = help, settings(help)

COL, YS, TBL, TREE, FOREST = {}, {}, {}, {}, {}
NUM, SYM = new(COL,{}), new(COL,{})   -- methods missing here: see COL

-- COL --------------------------------------------------------------------
-- What Num and Sym columns share: finding their best cut, and sending
-- rows left or right of it. Uppercase name = Num, else Sym.
fun Col(  txt,at) {
  txt, at = txt or "N", at or 0
  return (txt:match("^%u") and Num or Sym)(txt,at) }

-- Fill bins, per label of this column, with summaries of its rows'
-- targets; return two empty spares (seen, rest). Summaries are reset
-- and reused, never rebuilt: millions are needed, and fresh tables
-- here run 2-4 times slower. One extra bin holds symbols outside the
-- retained labels.
fun COL.bins(i,rows,targets,mk,bins) {
  let last,b = #i.labels
  for j = 1, last + 3 {
    if bins[j] { bins[j]:reset() } else { bins[j] = mk() }}
  for j, row in *rows {
    b = row.labels[i.at]
    if b > 0 { bins[b]:add(targets[j]) }}
  return bins[last+2], bins[last+3] }

fun xpect(a,b) {  -- size-weighted spread of two summaries
  return (a.n * a:div() + b.n * b:div()) / (a.n + b.n + 1e-32) }

-- This column's best legal cut: its bin and score, else nil.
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

fun COL.goes_left(i,v,row) {
  let b = row.labels[i.at]
  return b < 0 or (i.isnum and b <= v or b == v) }

fun COL.split(i,v,rows) {
  let yes,no = {}, {}
  for row in *rows {
    push(i:goes_left(v,row) and yes or no,row) }
  return yes, no }

-- NUM --------------------------------------------------------------------
-- A numeric column, or a numeric target: count, sum, sum of squares
-- (totals add and subtract exactly; mean and spread are derived). Its
-- labels are bin boundaries. Name ends in "-": a goal to minimize.
fun Num(txt,at) {
  return new(NUM,{at=at, txt=txt, n=0, isnum=true, total=0, squares=0,
                  goal=txt:sub(-1) == "-" and 0 or 1}) }

fun NUM.add(i,v,  inc) {
  if v == "?" { return }
  inc = inc or 1
  i.n = i.n + inc
  if i.n <= 0 { return i:reset() }     -- removed all
  i.total   = i.total + inc * v
  i.squares = i.squares + inc * v * v }

fun NUM.mid(i) {  return i.n > 0 and i.total / i.n or 0 }

fun NUM.div(i) {
  if i.n < 2 { return 0 }
  return sqrt(max(0,i.squares - i.total * i.total / i.n) / (i.n - 1)) }

fun NUM.norm(i,v) {
  let z = (v - i:mid()) / (i:div() + 1e-32)
  z = max(-3,min(3,z))
  return 1 / (1 + math.exp(-1.7 * z)) }

fun NUM.labels_for(i,n,rows) {
  let out,vs,v,last = {}, {}
  for row in *rows {
    v = row[i.at]
    if v ~= "?" { push(vs,v) }}
  if #vs == 0 { return out }
  table.sort(vs)
  for j = 0, n - 1 {
    v = vs[1 + floor(j * #vs / n)]
    if v ~= last { last = push(out,v) }}
  return out }

fun NUM.label(i,v) {  return max(1,bisect(i.labels,v,true)) }

fun NUM.fold(i,num,inc,out) {
  out.n       = i.n + inc * num.n
  out.total   = i.total + inc * num.total
  out.squares = i.squares + inc * num.squares
  if out.n <= 0 { out:reset() }
  return out }

fun NUM.reset(i) {  i.n, i.total, i.squares = 0, 0, 0 }

fun NUM.split_bin(i,bin,seen,rest) {
  -- Move this bin from the right side to the left.
  return seen:fold(bin,1,seen), rest:fold(bin,-1,rest) }

-- SYM --------------------------------------------------------------------
-- A symbolic column: counts per value. Its labels are its commonest
-- values.
fun Sym(txt,at) {  return new(SYM,{at=at, txt=txt, n=0, has={}}) }

fun SYM.add(i,v,  inc) {
  if v == "?" { return }
  inc = inc or 1
  i.n = i.n + inc
  i.has[v] = (i.has[v] or 0) + inc }

fun SYM.mid(i) {                         -- mode; ties go to the name
  let best,most = nil, -1
  for v, c in i.has {
    if c > most or (c == most and tostring(v) < tostring(best)) {
      best, most = v, c }}
  return best }

fun keys_by_count(counts) {
  let out = {}
  for k in counts { push(out,k) }
  return sort(out,fun(a,b) {
    if counts[a] == counts[b] { return tostring(a) < tostring(b) }
    return counts[a] > counts[b] }) }

fun SYM.div(i) {              -- sorted: same float sum on every lua
  let e,p = 0
  for k in *keys_by_count(i.has) {
    if i.has[k] > 0 {
      p = i.has[k] / i.n
      e = e - p * log(p) }}
  return e / LOG2 }

fun SYM.labels_for(i,n) {
  let out,keys = {}, keys_by_count(i.has)
  for j = 1, min(n - 1,#keys) {
    out[j] = keys[j] }
  return out }

fun SYM.label(i,v) {
  for j, label in *i.labels {
    if label == v { return j }}
  return #i.labels + 1 }

fun SYM.split_bin(i,bin,tmp,total) {
  -- This bin against all the others; a Sym has no use for seen.
  return bin, total:fold(bin,-1,tmp) }

-- YS ---------------------------------------------------------------------
-- Class counts, the target of a classifier: an array indexed by label
-- 1..nk.
fun Ys(nk) {
  let has = {}
  for j = 1, nk { has[j] = 0 }
  return new(YS,{nk=nk, n=0, has=has}) }

fun YS.add(i,v) {
  if v > 0 {
    i.has[v] = i.has[v] + 1
    i.n = i.n + 1 }}

fun YS.mid(i) {
  let best,most = nil, -1
  for j = 1, i.nk {
    if i.has[j] > most {
      best, most = j, i.has[j] }}
  return best }

fun YS.div(i) {
  let s = 0
  if i.n < 2 { return 0 }
  for c in *i.has {
    if c > 0 { s = s - c * log(c) }}
  return (s / i.n + log(i.n)) / LOG2 }

fun YS.fold(i,ys,inc,out) {
  for j = 1, i.nk {
    out.has[j] = i.has[j] + inc * ys.has[j] }
  out.n = i.n + inc * ys.n
  return out }

fun YS.reset(i) {
  for j = 1, i.nk { i.has[j] = 0 }
  i.n = 0 }

-- TBL --------------------------------------------------------------------
-- Rows and their columns. Header's last char: + or - a goal, ! the
-- class, X skip. "?" cells are unknown. A row IS its csv cells (numeric
-- indexes), plus one named field: labels, its label per x column.
-- Known values get positive integer labels, and "?" is -1.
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
  let j
  inc = inc or 1
  if inc > 0 { push(i.rows,row)
  } else { for at, r in *i.rows {
         if r == row { j = at; break }}
       table.remove(i.rows,j) }
  for col in *i.cols.all { col:add(row[col.at],inc) }
  return row }

fun TBL.mids(i) {                        -- centroid
  return map(i.cols.all,fun(col) { return col:mid() }) }

fun TBL.disty(i,row) {
  let d,n,v = 0, 0
  for col in *i.cols.y {
    v = row[col.at]
    if v ~= "?" {
      d = d + ((col:norm(v) - col.goal) ^ 2)
      n = n + 1 }}
  return (d / max(n,1)) ^ 0.5 }

fun tolabel(col,v) {  return v == "?" and -1 or col:label(v) }

fun TBL.labelcols(i) {
  let klass,cols = i.cols.klass, {}
  for j, col in *i.cols.x {
    col.labels = col:labels_for(the.nbins,i.rows)
    cols[j] = col }
  i.nk = 0
  if klass and not klass.isnum {
    klass.labels = klass:labels_for(math.huge)
    push(cols,klass)
    i.nk = #klass.labels }
  return cols }

fun TBL.labelall(i) {
  let cols = i:labelcols()
  for row in *i.rows {
    row.labels = {}
    for col in *cols {
      row.labels[col.at] = tolabel(col,row[col.at]) }}}

-- TREE -------------------------------------------------------------------
-- Cut on the best column, send rows left or right, recurse.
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

fun TREE.leaf_of(i,row) {
  let labels,l = row.labels     -- goes_left, inlined: no calls per node
  while i.yes {
    l = labels[i.at]
    if l < 0 { i = i.yes
    } elseif i.isnum { i = l <= i.v and i.yes or i.no
    } else { i = l == i.v and i.yes or i.no }}
  return i }

-- FOREST -----------------------------------------------------------------
-- Many trees, each on a random half of (capped) rows; they vote.
fun capped(rows,y,n,  nk) {
  let out,counts,b = {}, {}
  if not nk { return pick(rows,n) }
  for row in *shuffle(rows) {
    b = y(row)
    counts[b] = (counts[b] or 0) + 1
    if counts[b] <= n { push(out,row) }}
  return out }

fun Forest(tb,rows,y,  mk) {
  -- bins: scratch summaries, shared by all this forest's trees.
  let xcols,i,bins,nk,m,cap,sample = tb.cols.x, new(FOREST,{}), {}
  mk = mk or fun() { return Ys(tb.nk) }
  nk = mk().nk
  m = the.rf and nk and ceil(sqrt(#xcols)) or nil
  cap = nk and the.cap or the.rcap
  if cap ~= 0 { rows = capped(rows,y,cap,nk) }
  for j = 1, the.trees {
    sample = the.trees == 1 and rows or pick(rows,floor(#rows / 2))
    i[j] = Tree(sample,y,xcols,mk,m,the.leaf,the.maxd,bins) }
  return i }

fun FOREST.vote(i,row) {
  let nk,out,w,ys = i[1].ys.nk, {}, #i
  for tree in *i {
    ys = tree:leaf_of(row).ys
    for j = 1, nk {
      out[j] = (out[j] or 0) + (ys.has[j] / ys.n / w) }}
  return out }

fun FOREST.votes(i,rows,y) {
  return map(rows,fun(row) {
    return {y(row), i:vote(row)}}) }

fun FOREST.predict(i,row) {
  let s = 0
  for tree in *i { s = s + tree:leaf_of(row).ys:mid() }
  return s / #i }

-- ACQUIRE ----------------------------------------------------------------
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

fun ask(both,best,rest,row,y) {       -- label row; best keeps top
  let worst
  both:add(best:add(row))
  while #best.rows > floor((#both.rows) ^ the.bexp) {
    worst = best.rows[1]
    for r in *best.rows {
      if y(r) > y(worst) { worst = r }}
    best:add(rest:add(worst),-1) }}

-- The pool, re-sorted so the most promising row (nearest best,
-- furthest from rest) sits last, where table.remove takes it.
fun ranked(pool,both,best,rest) {
  let bm,rm = best:mids(), rest:mids()
  return keysort(pool,fun(r) {
    return distx(both,r,rm) - distx(both,r,bm) }) }

fun acquire(tb,y,warm,budget,smart) {
  let pool,head,both,best,rest
  pool = pick(tb.rows,the.pool)
  head = {tb.cols.names}
  both, best, rest = Tbl(head), Tbl(head), Tbl(head)
  for _ = 1, warm {
    ask(both,best,rest,table.remove(pool),y) }
  while #both.rows < budget and #pool > 0 {
    if smart { pool = ranked(pool,both,best,rest) }
    ask(both,best,rest,table.remove(pool),y) }
  return both, best, rest }

-- A key over test rows: the disty of the nearest labelled row.
fun byKnn(tb,both) {
  let xy = map(both.rows,fun(r) { return {r, tb:disty(r)}})
  return fun(r) {
    let bd,by,d = math.huge
    for p in *xy {
      d = distx(both,r,p[1])
      if d < bd or (d == bd and p[2] < by) { bd, by = d, p[2] }}
    return by }}

-- Utilities --------------------------------------------------------------
-- Reading csv files.
fun thing(v) {
  v = v:match("^%s*(.-)%s*$");  return tonumber(v) or v }

fun csv(file) {
  let out,s,t = {}
  file = file:gsub("^~",os.getenv("HOME"))
  for line in io.lines(file) {
    s = line:gsub("\r",""):match("^%s*(.-)%s*$")
    if s ~= "" {
      t = {}
      for v in (s .. ","):gmatch("(.-),") {
        push(t,thing(v)) }
      push(out,t) }}
  return out }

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
  let out,k = {t[1]}
  for j = 2, #t {
    k = rand(j)
    out[j] = out[k]
    out[k] = t[j] }
  return out }

-- The first n (default: all) of t, shuffled.
fun pick(t,  n) {
  let out = {}
  n = n and n < #t and n or #t
  t = shuffle(t)
  for j = 1, n { out[j] = t[j] }
  return out }

-- Lists.
fun push(t,x) { t[1+#t]=x; return x }

fun map(t,fn) {
  let out={}; for j,v in ipairs(t) { out[j]=fn(v) }; return out }

-- table.sort returns nothing; sort returns the (sorted) table.
fun sort(t,fn) {  table.sort(t,fn); return t }

-- A copy of t, sorted ascending on fn(item); each item keyed once.
fun keysort(t,fn) {
  let key,out = {}, {}
  for j, v in *t {
    key[v] = fn(v)
    out[j] = v }
  return sort(out,fun(a,b) { return key[a] < key[b] }) }

fun bisect(t,v,  le) {
  let lo,hi,mid,below = 1, #t + 1
  while lo < hi {
    mid = floor((lo + hi) / 2)
    below = le and t[mid] <= v or (not le and t[mid] < v)
    if below { lo = mid + 1 } else { hi = mid }}
  return lo - 1 }

return _ENV
