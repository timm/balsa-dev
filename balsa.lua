-- vim: set ts=2 sw=2 sts=2 et cc=75:
local help = [[
balsa: csv data, bins, decision trees, forests, and AUC
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license

Base options:
  -s --seed=1234567891  random number seed (Park-Miller)
  -b --bins=16          labels per numeric column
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
local _ENV = setmetatable({},{__index = _G or _ENV})
if setfenv then setfenv(1,_ENV) end

local floor, ceil, sqrt = math.floor, math.ceil, math.sqrt
local max,min,log,LOG2 = math.max, math.min, math.log, math.log(2)
local abs = math.abs

function new(mt,t)  mt.__index = mt; return setmetatable(t,mt) end

-- Config: every --key=value in the help string is a default.
function coerce(s)
  return tonumber(s) or s=="true" or (s~="false" and s) end

function settings(txt)
  local u = {}
  for k, v in txt:gmatch("%-%-(%w+)=(%S+)") do u[k] = coerce(v) end
  return u end

_ENV.help, the = help, settings(help)

COL, YS, TBL, TREE, FOREST = {}, {}, {}, {}, {}
NUM, SYM = new(COL,{}), new(COL,{})   -- methods missing here: see COL

-- COL --------------------------------------------------------------------
-- What Num and Sym columns share: finding their best cut, and sending
-- rows left or right of it. Uppercase name = Num, else Sym.
function Col(  txt,at)
  local c
  txt, at = txt or "N", at or 0
  c = txt:byte(1)                       -- byte, not match: JIT-able
  return (c >= 65 and c <= 90 and Num or Sym)(txt,at) end  -- A..Z: Num

local POOLS = setmetatable({},{__mode="k"})  -- mk -> spare summaries

-- Per label of this column, a summary of its rows' targets; then two
-- empty spares (seen, rest). Summaries are reused, not rebuilt: one
-- pool per mk (so per forest). One extra bin holds symbols outside the
-- retained labels.
function COL.bins(i,rows,targets,mk)
  local last,pool,label = #i.labels, POOLS[mk]
  if not pool then pool = {}; POOLS[mk] = pool end
  for b = 1, last + 3 do
    if pool[b] then pool[b]:reset() else pool[b] = mk() end end
  for j, row in ipairs(rows) do
    label = row.labels[i.at]
    if label > 0 then pool[label]:add(targets[j]) end end
  return pool, pool[last+2], pool[last+3] end

function xpect(a,b)  -- size-weighted spread of two summaries
  return (a.n * a:div() + b.n * b:div()) / (a.n + b.n + 1e-32) end

function COL.cuts(i,rows,targets,mk,leaf,best)
  local last,bins,seen,rest,left,right = #i.labels
  bins, seen, rest = i:bins(rows,targets,mk)
  for b = 1, last + 1 do rest:fold(bins[b],1,rest) end
  -- Numeric cuts shrink rest. Symbolic cuts use it as a fixed total.
  for b = 1, last do
    left, right = i:split_bin(bins[b],seen,rest)
    if leaf <= min(left.n,right.n) then
      best(i,xpect(left,right),b) end end end

function COL.goes_left(i,v,row)
  local label = row.labels[i.at]
  return label < 0 or (i.isnum and label <= v or label == v) end

function COL.split(i,v,rows)
  local yes,no = {}, {}
  for _, row in ipairs(rows) do
    push(i:goes_left(v,row) and yes or no,row) end
  return yes, no end

-- NUM --------------------------------------------------------------------
-- A numeric column, or a numeric target: count, mean, spread. Its
-- labels are bin boundaries. Name ends in "-": a goal to minimize.
function Num(txt,at)                        -- goal 0 if txt ends in "-"
  return new(NUM,{at=at, txt=txt, n=0, isnum=true, mu=0, m2=0,
                  goal=txt:byte(-1) == 45 and 0 or 1}) end

function NUM.add(i,v,  inc)
  local d
  if v == "?" then return end
  inc = inc or 1
  i.n = i.n + inc
  if i.n <= 0 then i.n, i.mu, i.m2 = 0, 0, 0; return end  -- removed all
  d = v - i.mu
  i.mu = i.mu + inc * d / i.n
  i.m2 = max(0,i.m2 + inc * d * (v - i.mu)) end

function NUM.mid(i)  return i.mu end

function NUM.div(i)  return i.n < 2 and 0 or sqrt(i.m2 / (i.n - 1)) end

function NUM.norm(i,v)
  local z = (v - i.mu) / (i:div() + 1e-32)
  z = max(-3,min(3,z))
  return 1 / (1 + math.exp(-1.7 * z)) end

function NUM.labels_for(i,n,rows)
  local labels,values,v,last = {}, {}
  for _, row in ipairs(rows) do
    v = row[i.at]
    if v ~= "?" then push(values,v) end end
  if #values == 0 then return labels end
  table.sort(values)
  for j = 0, n - 1 do
    v = values[1 + floor(j * #values / n)]
    if v ~= last then last = push(labels,v) end end
  return labels end

function NUM.label(i,v)  return max(1,bisect(i.labels,v,true)) end

function NUM.fold(i,num,inc,u)
  local n,mu,gap,between = i.n + inc * num.n
  if n <= 0 then
    u.n, u.mu, u.m2 = 0, 0, 0
    return u end
  mu = i.mu + inc * num.n * (num.mu - i.mu) / n
  -- The gap uses the mean of the smaller summary.
  gap = num.mu - (n < i.n and mu or i.mu)
  between = min(n,i.n) * num.n * gap * gap / max(n,i.n)
  u.m2 = max(0,i.m2 + inc * (num.m2 + between))
  u.mu, u.n = mu, n
  return u end

function NUM.reset(i)  i.n, i.mu, i.m2 = 0, 0, 0 end

function NUM.split_bin(i,bin,seen,rest)
  -- Move this bin from the right side to the left.
  return seen:fold(bin,1,seen), rest:fold(bin,-1,rest) end

-- SYM --------------------------------------------------------------------
-- A symbolic column: counts per value. Its labels are its commonest
-- values.
function Sym(txt,at)  return new(SYM,{at=at, txt=txt, n=0, has={}}) end

function SYM.add(i,v,  inc)
  if v == "?" then return end
  inc = inc or 1
  i.n = i.n + inc
  i.has[v] = (i.has[v] or 0) + inc end

function SYM.mid(i)                         -- mode; ties go to the name
  local best,most = nil, -1
  for v, c in pairs(i.has) do
    if c > most or (c == most and tostring(v) < tostring(best)) then
      best, most = v, c end end
  return best end

function sum(t,fn,  iter)
  local s=0;  for _, v in (iter or ipairs)(t) do s=s+fn(v) end
  return s end

function SYM.div(i)
  local fn = function(m) return m > 0 and -(m / i.n*log(m /i.n)) or 0 end
  return sum(i.has,fn,pairs) / LOG2 end

function keys_by_count(counts)
  local keys = {}
  for key in pairs(counts) do push(keys,key) end
  table.sort(keys,function(a,b)
    if counts[a] == counts[b] then return tostring(a) < tostring(b) end
    return counts[a] > counts[b] end)
  return keys end

function SYM.labels_for(i,n)
  local labels,ranked = {}, keys_by_count(i.has)
  for j = 1, min(n - 1,#ranked) do
    labels[j] = ranked[j] end
  return labels end

function SYM.label(i,v)
  for j, label in ipairs(i.labels) do
    if label == v then return j end end
  return #i.labels + 1 end

function SYM.split_bin(i,bin,tmp,total)
  -- This bin against all the others; a Sym has no use for seen.
  return bin, total:fold(bin,-1,tmp) end

-- YS ---------------------------------------------------------------------
-- Class counts, the target of a classifier: an array indexed by label
-- 1..nk.
function Ys(nk)  return new(YS,{nk=nk, has={}}):reset() end

function YS.add(i,v)
  if v > 0 then
    i.has[v] = i.has[v] + 1
    i.n = i.n + 1 end end

function YS.mid(i)
  local best,most = nil, -1
  for j = 1, i.nk do
    if i.has[j] > most then
      best, most = j, i.has[j] end end
  return best end

function YS.div(i)
  local s = 0
  if i.n < 2 then return 0 end
  for _, c in ipairs(i.has) do
    if c > 0 then s = s - c * log(c) end end
  return (s / i.n + log(i.n)) / LOG2 end

function YS.fold(i,ys,inc,u)
  for j = 1, i.nk do
    u.has[j] = i.has[j] + inc * ys.has[j] end
  u.n = i.n + inc * ys.n
  return u end

function YS.reset(i)
  for j = 1, i.nk do i.has[j] = 0 end
  i.n = 0
  return i end

-- TBL --------------------------------------------------------------------
-- Rows and their columns. Header's last char: + or - a goal, ! the
-- class, X skip. "?" cells are unknown. A row IS its csv cells (numeric
-- indexes), plus one named field: labels, its label per x column.
-- Known values get positive integer labels, and "?" is -1.
local GOAL = {["+"]=true, ["-"]=true, ["!"]=true}  -- a name's last char

function Cols(names)
  local all,x,y,klass,col,suffix = {}, {}, {}, nil
  for at, txt in ipairs(names) do all[at] = Col(txt,at) end
  for j = #all, 1, -1 do
    col = all[j]
    suffix = col.txt:sub(-1)
    if suffix == "!" then klass = col end
    if suffix ~= "X" then push(GOAL[suffix] and y or x,col) end end
  return {names=names, all=all, x=x, y=y, klass=klass} end

function Tbl(rows)
  local i = new(TBL,{cols=Cols(rows[1]), rows={}})
  for j = #rows, 2, -1 do push(i.rows,rows[j]) end
  for _, col in ipairs(i.cols.all) do
    for _, row in ipairs(i.rows) do col:add(row[col.at]) end end
  i:labelall()
  return i end

-- Add (inc=1) or remove (inc=-1) one row; forgets the cached mids.
function TBL.add(i,row,  inc)
  local j
  inc, i._mids = inc or 1, nil
  if inc > 0 then push(i.rows,row)
  else for at, r in ipairs(i.rows) do
         if r == row then j = at; break end end
       table.remove(i.rows,j) end
  for _, col in ipairs(i.cols.all) do col:add(row[col.at],inc) end
  return row end

function TBL.mids(i)                        -- centroid, cached
  i._mids = i._mids or map(i.cols.all,function(col) return col:mid() end)
  return i._mids end

function TBL.disty(i,row)
  local d,n,v = 0, 0
  for _, col in ipairs(i.cols.y) do
    v = row[col.at]
    if v ~= "?" then
      d = d + ((col:norm(v) - col.goal) ^ 2)
      n = n + 1 end end
  return (d / max(n,1)) ^ 0.5 end

function tolabel(col,v)  return v == "?" and -1 or col:label(v) end

function TBL.labelcols(i)
  local klass,cols = i.cols.klass, {}
  for j, col in ipairs(i.cols.x) do
    col.labels = col:labels_for(the.bins,i.rows)
    cols[j] = col end
  i.nk = 0
  if klass and not klass.isnum then
    klass.labels = klass:labels_for(math.huge)
    push(cols,klass)
    i.nk = #klass.labels end
  return cols end

function TBL.labelall(i)
  local cols = i:labelcols()
  for _, row in ipairs(i.rows) do
    row.labels = {}
    for _, col in ipairs(cols) do
      row.labels[col.at] = tolabel(col,row[col.at]) end end end

-- TREE -------------------------------------------------------------------
-- Cut on the best column, send rows left or right, recurse.
function argmost(better)
  local best,score,detail
  return function(x,s,d)
    if x and (score == nil or better(s,score)) then
      best, score, detail = x, s, d end
    return best, score, detail end end

function best_cut(xcols,rows,targets,mk,m,leaf)
  local best,col,_,bin = argmost(function(a,b) return a < b end)
  for _, col in ipairs(pick(xcols,m)) do
    col:cuts(rows,targets,mk,leaf,best) end
  col, _, bin = best()
  return col, bin end

function adds(vs,  col,add)
  col = col or Col()
  add = add or col.add
  for _, v in ipairs(vs) do add(col,v) end end

function Tree(rows,y,xcols,mk,m,leaf,maxd,  lvl)
  local targets,i,col,v,yes,no = map(rows,y)
  lvl, i = lvl or 0, new(TREE,{ys=mk()})
  if lvl < maxd then col, v = best_cut(xcols,rows,targets,mk,m,leaf) end
  if col then
    yes, no = col:split(v,rows)
    if min(#yes,#no) >= max(1,leaf) then
      i.col, i.v = col, v
      i.at, i.isnum = col.at, col.isnum   -- copies, for leaf_of's walk
      i.yes = Tree(yes,y,xcols,mk,m,leaf,maxd,lvl + 1)
      i.no  = Tree(no,y,xcols,mk,m,leaf,maxd,lvl + 1) end end
  adds(targets,i.ys)
  return i end

function TREE.leaf_of(i,row)
  local labels,l = row.labels     -- goes_left, inlined: no calls per node
  while i.yes do
    l = labels[i.at]
    if l < 0 then i = i.yes
    elseif i.isnum then i = l <= i.v and i.yes or i.no
    else i = l == i.v and i.yes or i.no end end
  return i end

-- FOREST -----------------------------------------------------------------
-- Many trees, each on a random half of (capped) rows; they vote.
function capped(rows,y,n,  nk)
  local shuffled,kept,counts,label = shuffle(rows), {}
  if not nk then
    for j = 1, min(n,#shuffled) do kept[j] = shuffled[j] end
    return kept end
  counts = {}
  for _, row in ipairs(shuffled) do
    label = y(row)
    counts[label] = (counts[label] or 0) + 1
    if counts[label] <= n then
      push(kept,row) end end
  return kept end

function Forest(tb,rows,y,  mk)
  local xcols,i,nk,m,cap,sample = tb.cols.x, new(FOREST,{})
  mk = mk or function() return Ys(tb.nk) end
  nk = mk().nk
  m = the.rf and nk and ceil(sqrt(#xcols)) or nil
  if nk then cap = the.cap else cap = the.rcap end
  if cap and cap ~= 0 then rows = capped(rows,y,cap,nk) end
  for j = 1, the.trees do
    sample = the.trees == 1 and rows or pick(rows,floor(#rows / 2))
    i[j] = Tree(sample,y,xcols,mk,m,the.leaf,the.maxd) end
  return i end

function FOREST.vote(i,row)
  local nk,h,w,ys = i[1].ys.nk, {}, #i
  for _, tree in ipairs(i) do
    ys = tree:leaf_of(row).ys
    for j = 1, nk do
      h[j] = (h[j] or 0) + (ys.has[j] / ys.n / w) end end
  return h end

function FOREST.votes(i,rows,y)
  return map(rows,function(row)
    return {y(row), i:vote(row)} end) end

function FOREST.predict(i,row)
  local s = 0
  for _, tree in ipairs(i) do s = s + tree:leaf_of(row).ys:mid() end
  return s / #i end

-- ACQUIRE ----------------------------------------------------------------
-- Spend a label budget to find a good row: label the.warm random rows,
-- then, until the.budget, the unlabelled row nearest best and furthest
-- from rest. Best keeps the top (labelled)^the.bexp rows by y.
function gap(col,a,z)                       -- 0..1 in one column; ? far
  if a == "?" and z == "?" then return 1 end
  if not col.isnum then return a ~= z and 1 or 0 end
  a = a ~= "?" and col:norm(a) or (col:norm(z) < .5 and 1 or 0)
  z = z ~= "?" and col:norm(z) or (a < .5 and 1 or 0)
  return abs(a - z) end

function distx(tb,row,point)                -- Minkowski over tb's x cols
  local d,n = 0, 0
  for _, col in ipairs(tb.cols.x) do
    d = d + gap(col,row[col.at],point[col.at]) ^ the.p
    n = n + 1 end
  return (d / max(n,1)) ^ (1 / the.p) end

function label(both,best,rest,row,y)
  local worst
  both:add(best:add(row))
  while #best.rows > floor((#both.rows) ^ the.bexp) do
    worst = best.rows[1]
    for _, r in ipairs(best.rows) do
      if y(r) > y(worst) then worst = r end end
    best:add(rest:add(worst),-1) end end

function acquire(tb,y,warm,budget,smart)
  local pool,head,both,best,rest,bm,rm,dec
  pool = shuffle(tb.rows)
  for j = #pool, the.pool + 1, -1 do pool[j] = nil end
  head = {tb.cols.names}
  both, best, rest = Tbl(head), Tbl(head), Tbl(head)
  for _ = 1, warm do
    label(both,best,rest,table.remove(pool),y) end
  while #both.rows < budget and #pool > 0 do
    if smart then                           -- key each row once
      bm, rm = best:mids(), rest:mids()
      dec = map(pool,function(r)
        return {distx(both,r,rm) - distx(both,r,bm), r} end)
      table.sort(dec,function(p,q) return p[1] < q[1] end)
      for j, pr in ipairs(dec) do pool[j] = pr[2] end end
    label(both,best,rest,table.remove(pool),y) end
  return both, best, rest end

-- A key over test rows: the disty of the nearest labelled row.
function byKnn(tb,both)
  local xy = map(both.rows,function(r) return {r, tb:disty(r)} end)
  return function(r)
    local bd,by,d = math.huge
    for _, p in ipairs(xy) do
      d = distx(both,r,p[1])
      if d < bd or (d == bd and p[2] < by) then bd, by = d, p[2] end end
    return by end end

-- Utilities --------------------------------------------------------------
-- Reading csv files.
function thing(v)
  v = v:match("^%s*(.-)%s*$");  return tonumber(v) or v end

function csv(file)
  local rows,txt,row = {}
  file = file:gsub("^~",os.getenv("HOME"))
  for line in io.lines(file) do
    txt = line:gsub("\r",""):match("^%s*(.-)%s*$")
    if txt ~= "" then
      row = {}
      for cell in (txt .. ","):gmatch("(.-),") do
        push(row,thing(cell)) end
      push(rows,row) end end
  return rows end

-- Scoring.
function auc(pos,neg)
  local s = 0
  if #pos == 0 or #neg == 0 then return nil end
  table.sort(neg)
  for _, p in ipairs(pos) do
    s = s + ((bisect(neg,p) + bisect(neg,p,true)) / 2) end
  return s / (#pos * #neg) end

function aucs(wps)
  local n,sum,pos,neg,scores,a = 0, 0
  for c = 1, #wps[1][2] do
    pos, neg = {}, {}
    for _, wp in ipairs(wps) do
      scores = wp[1] == c and pos or neg
      push(scores,wp[2][c]) end
    a = auc(pos,neg)
    if a then
      n = n + #pos
      sum = sum + #pos * a end end
  return 100 * sum / max(n,1) end

-- Random numbers (Park-Miller: one seed, one answer, any interpreter).
-- Rand(seed) is a private generator; rand is the shared one.
function Rand(seed)
  return function(  n)
    seed = (16807 * seed) % 2147483647
    return 1 + floor((n or 1) * seed / 2147483647) end end

local seed = Rand(the.seed)

function srand(n)  seed = Rand(n) end

function rand(  n)  return seed(n) end

function shuffle(t)
  local u,k = {t[1]}
  for j = 2, #t do
    k = rand(j)
    u[j] = u[k]
    u[k] = t[j] end
  return u end

function pick(t,  n)
  local u = {}
  n = n and n < #t and n or #t
  if n <= 0 then return u end
  if n < #t then t = shuffle(t) end
  for j = 1, n do u[j] = t[j] end
  return u end

-- Lists.
function push(t,x) t[1+#t]=x; return x end

function map(t,fn)
  local u={}; for j,v in ipairs(t) do u[j]=fn(v) end; return u end

function bisect(t,v,  le)
  local lo,hi,mid,below = 1, #t + 1
  while lo < hi do
    mid = floor((lo + hi) / 2)
    below = le and t[mid] <= v or (not le and t[mid] < v)
    if below then lo = mid + 1 else hi = mid end end
  return lo - 1 end

return _ENV
