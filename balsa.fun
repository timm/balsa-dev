-- vim: set ts=2 sw=2 sts=2 et cc=75:
help = [[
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
-- balsa.fun: balsa.lua in a theoretical dialect. fun{} not
-- function..end; scratch vars sit after the gap in a header;
-- `for v in *t` walks a list's values, `for j,v in *t` adds the
-- index, `for k,v in t` walks a map. return stays. Nothing else
-- changes: same names, same comments, same algorithm.
floor, ceil, sqrt = math.floor, math.ceil, math.sqrt
max,min,log,LOG2 = math.max, math.min, math.log, math.log(2)
abs = math.abs

fun new(mt,t) { mt.__index = mt; return setmetatable(t,mt) }

-- Config: every --key=value in the help string is a default.
fun coerce(s) {
  return tonumber(s) or s=="true" or (s~="false" and s) }

fun settings(txt,  u) {
  u = {}
  for k, v in txt:gmatch("%-%-(%w+)=(%S+)") { u[k] = coerce(v) }
  return u }

the = settings(help)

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
fun COL.bins(i,rows,targets,mk,bins,  last,label) {
  last = #i.labels
  for b = 1, last + 3 {
    if bins[b] { bins[b]:reset() } else { bins[b] = mk() } }
  for j, row in *rows {
    label = row.labels[i.at]
    if label > 0 { bins[label]:add(targets[j]) } }
  return bins[last+2], bins[last+3] }

fun xpect(a,b) {  -- size-weighted spread of two summaries
  return (a.n * a:div() + b.n * b:div()) / (a.n + b.n + 1e-32) }

-- This column's best legal cut: its bin and score, else nil.
fun COL.cuts(i,rows,targets,mk,bins,leaf,  seen,rest,bin,score,
                                           left,right,s) {
  seen, rest = i:bins(rows,targets,mk,bins)
  for b = 1, #i.labels + 1 { rest:fold(bins[b],1,rest) }
  -- Numeric cuts shrink rest. Symbolic cuts use it as a fixed total.
  for b = 1, #i.labels {
    left, right = i:split_bin(bins[b],seen,rest)
    if leaf <= min(left.n,right.n) {
      s = xpect(left,right)
      if score == nil or s < score { bin, score = b, s } } }
  return bin, score }

fun COL.goes_left(i,v,row,  label) {
  label = row.labels[i.at]
  return label < 0 or (i.isnum and label <= v or label == v) }

fun COL.split(i,v,rows,  yes,no) {
  yes, no = {}, {}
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

fun NUM.mid(i) { return i.n > 0 and i.total / i.n or 0 }

fun NUM.div(i) {
  if i.n < 2 { return 0 }
  return sqrt(max(0,i.squares - i.total * i.total / i.n) / (i.n - 1)) }

fun NUM.norm(i,v,  z) {
  z = (v - i:mid()) / (i:div() + 1e-32)
  z = max(-3,min(3,z))
  return 1 / (1 + math.exp(-1.7 * z)) }

fun NUM.labels_for(i,n,rows,  labels,values,v,last) {
  labels, values = {}, {}
  for row in *rows {
    v = row[i.at]
    if v ~= "?" { push(values,v) } }
  if #values == 0 { return labels }
  table.sort(values)
  for j = 0, n - 1 {
    v = values[1 + floor(j * #values / n)]
    if v ~= last { last = push(labels,v) } }
  return labels }

fun NUM.label(i,v) { return max(1,bisect(i.labels,v,true)) }

fun NUM.fold(i,num,inc,u) {
  u.n       = i.n + inc * num.n
  u.total   = i.total + inc * num.total
  u.squares = i.squares + inc * num.squares
  if u.n <= 0 { u:reset() }
  return u }

fun NUM.reset(i) { i.n, i.total, i.squares = 0, 0, 0 }

fun NUM.split_bin(i,bin,seen,rest) {
  -- Move this bin from the right side to the left.
  return seen:fold(bin,1,seen), rest:fold(bin,-1,rest) }

-- SYM --------------------------------------------------------------------
-- A symbolic column: counts per value. Its labels are its commonest
-- values.
fun Sym(txt,at) { return new(SYM,{at=at, txt=txt, n=0, has={}}) }

fun SYM.add(i,v,  inc) {
  if v == "?" { return }
  inc = inc or 1
  i.n = i.n + inc
  i.has[v] = (i.has[v] or 0) + inc }

fun SYM.mid(i,  best,most) {       -- mode; ties go to the name
  best, most = nil, -1
  for v, c in i.has {
    if c > most or (c == most and tostring(v) < tostring(best)) {
      best, most = v, c } }
  return best }

fun keys_by_count(counts,  keys) {
  keys = {}
  for key in counts { push(keys,key) }
  table.sort(keys,fun(a,b) {
    if counts[a] == counts[b] { return tostring(a) < tostring(b) }
    return counts[a] > counts[b] })
  return keys }

fun SYM.div(i,  e,p) {           -- sorted: same float sum on every lua
  e = 0
  for k in *keys_by_count(i.has) {
    if i.has[k] > 0 {
      p = i.has[k] / i.n
      e = e - p * log(p) } }
  return e / LOG2 }

fun SYM.labels_for(i,n,  labels,keys) {
  labels, keys = {}, keys_by_count(i.has)
  for j = 1, min(n - 1,#keys) {
    labels[j] = keys[j] }
  return labels }

fun SYM.label(i,v) {
  for j, label in *i.labels {
    if label == v { return j } }
  return #i.labels + 1 }

fun SYM.split_bin(i,bin,tmp,total) {
  -- This bin against all the others; a Sym has no use for seen.
  return bin, total:fold(bin,-1,tmp) }

-- YS ---------------------------------------------------------------------
-- Class counts, the target of a classifier: an array indexed by label
-- 1..nk.
fun Ys(nk,  has) {
  has = {}
  for j = 1, nk { has[j] = 0 }
  return new(YS,{nk=nk, n=0, has=has}) }

fun YS.add(i,v) {
  if v > 0 {
    i.has[v] = i.has[v] + 1
    i.n = i.n + 1 } }

fun YS.mid(i,  best,most) {
  best, most = nil, -1
  for j = 1, i.nk {
    if i.has[j] > most {
      best, most = j, i.has[j] } }
  return best }

fun YS.div(i,  s) {
  s = 0
  if i.n < 2 { return 0 }
  for c in *i.has {
    if c > 0 { s = s - c * log(c) } }
  return (s / i.n + log(i.n)) / LOG2 }

fun YS.fold(i,ys,inc,u) {
  for j = 1, i.nk {
    u.has[j] = i.has[j] + inc * ys.has[j] }
  u.n = i.n + inc * ys.n
  return u }

fun YS.reset(i) {
  for j = 1, i.nk { i.has[j] = 0 }
  i.n = 0 }

-- TBL --------------------------------------------------------------------
-- Rows and their columns. Header's last char: + or - a goal, ! the
-- class, X skip. "?" cells are unknown. A row IS its csv cells (numeric
-- indexes), plus one named field: labels, its label per x column.
-- Known values get positive integer labels, and "?" is -1.
GOAL = {["+"]=true, ["-"]=true, ["!"]=true}  -- a name's last char

fun Cols(names,  all,x,y,klass,col,suffix) {
  all, x, y = {}, {}, {}
  for at, txt in *names { all[at] = Col(txt,at) }
  for j = #all, 1, -1 {
    col = all[j]
    suffix = col.txt:sub(-1)
    if suffix == "!" { klass = col }
    if suffix ~= "X" { push(GOAL[suffix] and y or x,col) } }
  return {names=names, all=all, x=x, y=y, klass=klass} }

fun Tbl(rows,  i) {
  i = new(TBL,{cols=Cols(rows[1]), rows={}})
  for j = #rows, 2, -1 { push(i.rows,rows[j]) }
  for col in *i.cols.all {
    for row in *i.rows { col:add(row[col.at]) } }
  i:labelall()
  return i }

-- Add (inc=1) or remove (inc=-1) one row.
fun TBL.add(i,row,  inc,j) {
  inc = inc or 1
  if inc > 0 { push(i.rows,row) }
  else {
    for at, r in *i.rows {
      if r == row { j = at; break } }
    table.remove(i.rows,j) }
  for col in *i.cols.all { col:add(row[col.at],inc) }
  return row }

fun TBL.mids(i) {                           -- centroid
  return map(i.cols.all,fun(col) { return col:mid() }) }

fun TBL.disty(i,row,  d,n,v) {
  d, n = 0, 0
  for col in *i.cols.y {
    v = row[col.at]
    if v ~= "?" {
      d = d + ((col:norm(v) - col.goal) ^ 2)
      n = n + 1 } }
  return (d / max(n,1)) ^ 0.5 }

fun tolabel(col,v) { return v == "?" and -1 or col:label(v) }

fun TBL.labelcols(i,  klass,cols) {
  klass, cols = i.cols.klass, {}
  for j, col in *i.cols.x {
    col.labels = col:labels_for(the.nbins,i.rows)
    cols[j] = col }
  i.nk = 0
  if klass and not klass.isnum {
    klass.labels = klass:labels_for(math.huge)
    push(cols,klass)
    i.nk = #klass.labels }
  return cols }

fun TBL.labelall(i,  cols) {
  cols = i:labelcols()
  for row in *i.rows {
    row.labels = {}
    for col in *cols {
      row.labels[col.at] = tolabel(col,row[col.at]) } } }

-- TREE -------------------------------------------------------------------
-- Cut on the best column, send rows left or right, recurse.
fun best_cut(xcols,rows,targets,mk,bins,m,leaf,  best,bin,score,b,s) {
  for col in *pick(xcols,m) {
    b, s = col:cuts(rows,targets,mk,bins,leaf)
    if b and (score == nil or s < score) {
      best, bin, score = col, b, s } }
  return best, bin }

fun Tree(rows,y,xcols,mk,m,leaf,maxd,  bins,lvl,targets,i,col,v,
                                       yes,no) {
  targets = map(rows,y)
  bins, lvl, i = bins or {}, lvl or 0, new(TREE,{ys=mk()})
  if lvl < maxd {
    col, v = best_cut(xcols,rows,targets,mk,bins,m,leaf) }
  if col {
    yes, no = col:split(v,rows)
    if min(#yes,#no) >= max(1,leaf) {
      i.col, i.v = col, v
      i.at, i.isnum = col.at, col.isnum   -- copies, for leaf_of's walk
      i.yes = Tree(yes,y,xcols,mk,m,leaf,maxd,bins,lvl + 1)
      i.no  = Tree(no,y,xcols,mk,m,leaf,maxd,bins,lvl + 1) } }
  for v in *targets { i.ys:add(v) }
  return i }

fun TREE.leaf_of(i,row,  labels,l) {
  labels = row.labels     -- goes_left, inlined: no calls per node
  while i.yes {
    l = labels[i.at]
    if l < 0 { i = i.yes }
    elseif i.isnum { i = l <= i.v and i.yes or i.no }
    else { i = l == i.v and i.yes or i.no } }
  return i }

-- FOREST -----------------------------------------------------------------
-- Many trees, each on a random half of (capped) rows; they vote.
fun capped(rows,y,n,  nk,kept,counts,label) {
  kept, counts = {}, {}
  if not nk { return pick(rows,n) }
  for row in *shuffle(rows) {
    label = y(row)
    counts[label] = (counts[label] or 0) + 1
    if counts[label] <= n { push(kept,row) } }
  return kept }

fun Forest(tb,rows,y,  mk,xcols,i,nk,m,cap,sample,bins) {
  xcols, i, bins = tb.cols.x, new(FOREST,{}), {}
  mk = mk or fun() { return Ys(tb.nk) }
  nk = mk().nk
  m = the.rf and nk and ceil(sqrt(#xcols)) or nil
  cap = nk and the.cap or the.rcap
  if cap ~= 0 { rows = capped(rows,y,cap,nk) }
  for j = 1, the.trees {
    sample = the.trees == 1 and rows or pick(rows,floor(#rows / 2))
    i[j] = Tree(sample,y,xcols,mk,m,the.leaf,the.maxd,bins) }
  return i }

fun FOREST.vote(i,row,  nk,h,w,ys) {
  nk, h, w = i[1].ys.nk, {}, #i
  for tree in *i {
    ys = tree:leaf_of(row).ys
    for j = 1, nk {
      h[j] = (h[j] or 0) + (ys.has[j] / ys.n / w) } }
  return h }

fun FOREST.votes(i,rows,y) {
  return map(rows,fun(row) { return {y(row), i:vote(row)} }) }

fun FOREST.predict(i,row,  s) {
  s = 0
  for tree in *i { s = s + tree:leaf_of(row).ys:mid() }
  return s / #i }

-- ACQUIRE ----------------------------------------------------------------
-- Spend a label budget to find a good row: label the.warm random rows,
-- then, until the.budget, the unlabelled row nearest best and furthest
-- from rest. Best keeps the top (labelled)^the.bexp rows by y.
fun gap(col,a,z) {                          -- 0..1 in one column; ? far
  if a == "?" and z == "?" { return 1 }
  if not col.isnum { return a ~= z and 1 or 0 }
  a = a ~= "?" and col:norm(a) or (col:norm(z) < .5 and 1 or 0)
  z = z ~= "?" and col:norm(z) or (a < .5 and 1 or 0)
  return abs(a - z) }

fun distx(tb,row,point,  d,n) {             -- Minkowski over tb's x cols
  d, n = 0, 0
  for col in *tb.cols.x {
    d = d + gap(col,row[col.at],point[col.at]) ^ the.p
    n = n + 1 }
  return (d / max(n,1)) ^ (1 / the.p) }

fun ask(both,best,rest,row,y,  worst) {  -- label row; best keeps top
  both:add(best:add(row))
  while #best.rows > floor((#both.rows) ^ the.bexp) {
    worst = best.rows[1]
    for r in *best.rows {
      if y(r) > y(worst) { worst = r } }
    best:add(rest:add(worst),-1) } }

-- The pool, re-sorted so the most promising row (nearest best,
-- furthest from rest) sits last, where table.remove takes it.
fun ranked(pool,both,best,rest,  bm,rm,dec) {
  bm, rm = best:mids(), rest:mids()
  dec = map(pool,fun(r) {
    return {distx(both,r,rm) - distx(both,r,bm), r} })
  table.sort(dec,fun(p,q) { return p[1] < q[1] })
  return map(dec,fun(pr) { return pr[2] }) }

fun acquire(tb,y,warm,budget,smart,  pool,head,both,best,rest) {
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
fun byKnn(tb,both,  xy) {
  xy = map(both.rows,fun(r) { return {r, tb:disty(r)} })
  return fun(r,  bd,by,d) {
    bd = math.huge
    for p in *xy {
      d = distx(both,r,p[1])
      if d < bd or (d == bd and p[2] < by) { bd, by = d, p[2] } }
    return by } }

-- Utilities --------------------------------------------------------------
-- Reading csv files.
fun thing(v) {
  v = v:match("^%s*(.-)%s*$");  return tonumber(v) or v }

fun csv(file,  rows,txt,row) {
  rows = {}
  file = file:gsub("^~",os.getenv("HOME"))
  for line in io.lines(file) {
    txt = line:gsub("\r",""):match("^%s*(.-)%s*$")
    if txt ~= "" {
      row = {}
      for cell in (txt .. ","):gmatch("(.-),") {
        push(row,thing(cell)) }
      push(rows,row) } }
  return rows }

-- Random numbers (Park-Miller: one seed, one answer, any interpreter).
-- Rand(seed) is a private generator; rand is the shared one.
fun Rand(seed) {
  return fun(  n) {
    seed = (16807 * seed) % 2147483647
    return 1 + floor((n or 1) * seed / 2147483647) } }

seed = Rand(the.seed)

fun srand(n) { seed = Rand(n) }

fun rand(  n) { return seed(n) }

fun shuffle(t,  u,k) {
  u = {t[1]}
  for j = 2, #t {
    k = rand(j)
    u[j] = u[k]
    u[k] = t[j] }
  return u }

-- The first n (default: all) of t, shuffled.
fun pick(t,  n,u) {
  u = {}
  n = n and n < #t and n or #t
  t = shuffle(t)
  for j = 1, n { u[j] = t[j] }
  return u }

-- Lists.
fun push(t,x) { t[1+#t] = x; return x }

fun map(t,fn,  u) {
  u = {}; for j, v in *t { u[j] = fn(v) }; return u }

fun bisect(t,v,  le,lo,hi,mid,below) {
  lo, hi = 1, #t + 1
  while lo < hi {
    mid = floor((lo + hi) / 2)
    below = le and t[mid] <= v or (not le and t[mid] < v)
    if below { lo = mid + 1 } else { hi = mid } }
  return lo - 1 }
