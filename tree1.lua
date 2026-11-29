-- vim: set ts=2 sw=2 sts=2 et cc=75:
-- Enuf learner: CSV data, bins, decision trees, forests, and AUC.
-- (c) 2026 Tim Menzies <timm@ieee.org>, MIT license
-- Keep module functions in the exported environment, with global fallback.
local _ENV = setmetatable({},{__index = _G or _ENV})
if setfenv then setfenv(1,_ENV) end

local floor, ceil, sqrt = math.floor, math.ceil, math.sqrt
local max,min,log,LOG2 = math.max, math.min, math.log, math.log(2)

the = {seed=1234567891, prudence=0.01, bins=16, trees=30,
       cap=200, rcap=1000, leaf=2, maxd=30, rf=true}

-- Random -----------------------------------------------------------------
local seed = the.seed

function srand(n)  seed = n end

function rand(  n)
  seed = (16807 * seed) % 2147483647
  return 1 + floor((n or 1) * seed / 2147483647) end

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
  for j = 1, ceil(n) do u[j] = t[j] end
  return u end

function push(t,x) t[1+#t]=x; return x end

function map(t,fn)
  local u={}; for j,v in ipairs(t) do u[j]=fn(v) end; return u end

function sum(t,fn,  iter)
  local s=0;  for _, v in (iter or ipairs)(t) do s=s+fn(v) end
  return s end

function keys_by_count(counts)
  local keys = {}
  for key in pairs(counts) do push(keys,key) end
  table.sort(keys,function(a,b)
    if counts[a] == counts[b] then return tostring(a) < tostring(b) end
    return counts[a] > counts[b] end)
  return keys end

-- CSV --------------------------------------------------------------------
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

-- Data -------------------------------------------------------------------
-- Header: Uppercase = Num, else Sym. Last char: ! class, X skip.
-- "?" cells unknown. A row IS its csv cells (numeric indexes),
-- plus one named field: labels, its label per x column.
Num, Sym, Counts, Data = {}, {}, {}, {}

function Col(  txt,at)
  txt = (txt == nil) and "N" or txt
  at = (at == nil) and 0 or at
  local c = txt:byte(1)                  -- byte, not match: JIT-able
  if c >= 65 and c <= 90 then           -- A..Z: numeric
    return {at=at, txt=txt, n=0, isnum=true, mu=0, m2=0,
            goal=txt:byte(-1) == 45 and 0 or 1} end  -- ends in "-"
  return {at=at, txt=txt, n=0, has={}} end

function Num.add(i,v,  inc)
  local d
  if v == "?" then return end
  inc = inc or 1
  i.n = i.n + inc
  d = v - i.mu
  i.mu = i.mu + inc * d / i.n
  i.m2 = max(0,i.m2 + inc * d * (v - i.mu)) end

function Sym.add(i,v,  inc)
  if v == "?" then return end
  inc = inc or 1
  i.n = i.n + inc
  i.has[v] = (i.has[v] or 0) + inc end

function Counts.add(i,v)
  if v > 0 then
    i.has[v] = i.has[v] + 1
    i.n = i.n + 1 end end

function adds(vs,  col,add)
  col = col or Col()
  add = add or (col.isnum and Num.add or col.nk and Counts.add or Sym.add)
  for _, v in ipairs(vs) do add(col,v) end
  return col end

function Num.div(i)  return i.n < 2 and 0 or sqrt(i.m2 / (i.n - 1)) end

function Sym.div(i)
  local fn = function(m) return m > 0 and -(m / i.n*log(m /i.n)) or 0 end
  return sum(i.has,term,fn) / LOG2 end

-- class counts: an array indexed by label 1..nk
function zeros(n)
  local u = {}
  for j = 1, n do u[j] = 0 end
  return u end

function Ys(nk)  return {nk=nk, n=0, has=zeros(nk)} end

function Counts.reset(i)
  for j = 1, i.nk do i.has[j] = 0 end
  i.n = 0 end

function Num.reset(i)  i.n, i.mu, i.m2 = 0, 0, 0 end

function Counts.fold(i,b,inc,u)
  for j = 1, i.nk do
    u.has[j] = i.has[j] + inc * b.has[j] end
  u.n = i.n + inc * b.n
  return u end

function Num.fold(i,b,inc,u)
  local n,mu,gap,between = i.n + inc * b.n
  if n <= 0 then
    u.n, u.mu, u.m2 = 0, 0, 0
    return u end
  mu = i.mu + inc * b.n * (b.mu - i.mu) / n
  -- The gap uses the mean of the smaller summary.
  gap = b.mu - (n < i.n and mu or i.mu)
  between = min(n,i.n) * b.n * gap * gap / max(n,i.n)
  u.m2 = max(0,i.m2 + inc * (b.m2 + between))
  u.mu, u.n = mu, n
  return u end

function Counts.div(i)
  local s = 0
  if i.n < 2 then return 0 end
  for _, c in ipairs(i.has) do
    if c > 0 then s = s - c * log(c) end end
  return (s / i.n + log(i.n)) / LOG2 end

function Num.norm(i,v)
  local z = (v - i.mu) / (Num.div(i) + 1e-32)
  z = max(-3,min(3,z))
  return 1 / (1 + math.exp(-1.7 * z)) end

function Data.disty(i,row)
  local d,n,v = 0, 0
  for _, col in ipairs(i.cols.y) do
    v = row[col.at]
    if v ~= "?" then
      d = d + ((Num.norm(col,v) - col.goal) ^ 2)
      n = n + 1 end end
  return (d / max(n,1)) ^ 0.5 end

function Num.mid(i)  return i.mu end

function Counts.mid(i)
  local best,most = nil, -1
  for j = 1, i.nk do
    if i.has[j] > most then
      best, most = j, i.has[j] end end
  return best end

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

-- Labels -----------------------------------------------------------------
-- Known values use positive integers, and "?" is -1. Each column's
-- labels table records the numeric bin boundaries or symbolic values.
function bisect(t,v,  le)
  local lo,hi,mid,below = 1, #t + 1
  while lo < hi do
    mid = floor((lo + hi) / 2)
    below = le and t[mid] <= v or (not le and t[mid] < v)
    if below then lo = mid + 1 else hi = mid end end
  return lo - 1 end

function Num.labels_for(i,n,rows)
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

function Sym.labels_for(i,n)
  local labels,ranked = {}, keys_by_count(i.has)
  for j = 1, min(n - 1,#ranked) do
    labels[j] = ranked[j] end
  return labels end

function tolabel(col,v)
  if v == "?" then return -1 end
  return (col.isnum and Num.label or Sym.label)(col,v) end

function Num.label(i,v)  return max(1,bisect(i.labels,v,true)) end

function Sym.label(i,v)
  for j, label in ipairs(i.labels) do
    if label == v then return j end end
  return #i.labels + 1 end

function Data.labelcols(i)
  local klass,cols,fn = i.cols.klass, {}
  for j, col in ipairs(i.cols.x) do
    fn = col.isnum and Num.labels_for or Sym.labels_for
    col.labels = fn(col,the.bins,i.rows)
    cols[j] = col end
  i.nk = 0
  if klass and not klass.isnum then
    klass.labels = Sym.labels_for(klass,math.huge)
    push(cols,klass)
    i.nk = #klass.labels end
  return cols end

function Data.labelall(i)
  local cols = Data.labelcols(i)
  for _, row in ipairs(i.rows) do
    row.labels = {}
    for _, col in ipairs(cols) do
      row.labels[col.at] = tolabel(col,row[col.at]) end end end

function Data.new(rows)
  local tb,add = {cols=Cols(rows[1]), rows={}}
  for j = #rows, 2, -1 do push(tb.rows,rows[j]) end
  for _, col in ipairs(tb.cols.all) do
    add = col.isnum and Num.add or Sym.add
    for _, row in ipairs(tb.rows) do add(col,row[col.at]) end end
  Data.labelall(tb)
  return tb end

Tbl = Data.new

-- Trees ------------------------------------------------------------------
function argmost(better)
  local best,score,detail

  return function(x,s,d)
    if x and (score == nil or better(s,score)) then
      best, score, detail = x, s, d end
    return best, score, detail end end

Tree = {}

function Tree.split_score(a,b,div)
  return (a.n * div(a) + b.n * div(b)) / (a.n + b.n + 1e-32) end

local POOLS = setmetatable({},{__mode="k"})  -- mk -> spare summaries

-- Per label of column i, a summary of its rows' targets. Summaries are
-- reused, not rebuilt: one pool per mk (so per forest). One extra holds
-- symbols outside the retained labels; then come three spares.
function Tree.bins(i,rows,targets,mk,ops)
  local last,pool,add,label = #i.labels, POOLS[mk], ops.add
  if not pool then pool = {}; POOLS[mk] = pool end
  for b = 1, last + 4 do
    if pool[b] then ops.reset(pool[b]) else pool[b] = mk() end end
  for j, row in ipairs(rows) do
    label = row.labels[i.at]
    if label > 0 then add(pool[label],targets[j]) end end
  return pool end

function Tree.cuts(i,rows,targets,mk,leaf,best,ops)
  local last,fold,bins,prefix,remaining,scratch,split,left,right
  last, fold = #i.labels, ops.fold
  bins = Tree.bins(i,rows,targets,mk,ops)
  prefix, remaining, scratch = bins[last+2], bins[last+3], bins[last+4]
  for b = 1, last + 1 do fold(remaining,bins[b],1,remaining) end
  -- Numeric cuts shrink remaining. Symbolic cuts use it as a fixed total.
  split = i.isnum and Num.split_bin or Sym.split_bin
  for b = 1, last do
    left, right = split(bins[b],prefix,remaining,scratch,fold)
    if leaf <= min(left.n,right.n) then
      best(i,Tree.split_score(left,right,ops.div),b) end end end

function Num.split_bin(bin,prefix,remaining,_,fold)
  -- Move this bin from the right side to the left.
  return fold(prefix,bin,1,prefix), fold(remaining,bin,-1,remaining) end

function Sym.split_bin(bin,_,total,scratch,fold)
  return bin, fold(total,bin,-1,scratch) end

function Tree.best_cut(xcols,rows,targets,mk,m,leaf,ops)
  local best,col,score,bin = argmost(function(a,b) return a < b end)
  for _, col in ipairs(pick(xcols,m)) do
    Tree.cuts(col,rows,targets,mk,leaf,best,ops) end
  col, score, bin = best()
  return col, bin, score end

function Tree.goes_left(col,v,row)
  local label = row.labels[col.at]
  if label < 0 then return true end
  if col.isnum then return label <= v end
  return label == v end

function Tree.split(col,v,rows)
  local yes,no = {}, {}
  for _, row in ipairs(rows) do
    push(Tree.goes_left(col,v,row) and yes or no,row) end
  return yes, no end

function Tree.new(rows,y,xcols,mk,m,leaf,maxd,  lvl,ops)
  local targets,node,col,v,yes,no = map(rows,y), {ys=mk(), n=#rows}
  lvl, ops = lvl or 0, ops or (node.ys.nk and Counts or Num)
  if lvl < maxd then
    col, v = Tree.best_cut(xcols,rows,targets,mk,m,leaf,ops) end
  if col then
    yes, no = Tree.split(col,v,rows)
    if min(#yes,#no) >= max(1,leaf) then
      node.col, node.v, node.at, node.isnum = col, v, col.at, col.isnum
      node.yes = Tree.new(yes,y,xcols,mk,m,leaf,maxd,lvl + 1,ops)
      node.no  = Tree.new(no,y,xcols,mk,m,leaf,maxd,lvl + 1,ops) end end
  adds(targets,node.ys,ops.add)
  return node end

function Tree.leaf_of(i,row)
  local labels,l = row.labels     -- goes_left, inlined: no calls per node
  while i.yes do
    l = labels[i.at]
    if l < 0 then i = i.yes
    elseif i.isnum then i = l <= i.v and i.yes or i.no
    else i = l == i.v and i.yes or i.no end end
  return i end

-- Forest -----------------------------------------------------------------
Forest = {}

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

function Forest.new(tb,rows,y,  mk)
  local xcols,trees,nk,m,cap,sample,ops = tb.cols.x, {}
  mk = mk or function() return Ys(tb.nk) end
  nk = mk().nk
  ops = nk and Counts or Num
  m = the.rf and nk and ceil(sqrt(#xcols)) or nil
  if nk then cap = the.cap else cap = the.rcap end
  if cap and cap ~= 0 then rows = capped(rows,y,cap,nk) end
  for j = 1, the.trees do
    sample = the.trees == 1 and rows or pick(rows,floor(#rows / 2))
    trees[j] = Tree.new(sample,y,xcols,mk,m,the.leaf,the.maxd,0,ops) end
  return trees end

function Forest.vote(i,row)
  local nk,h,w,ys = i[1].ys.nk, nil, #i
  h = zeros(nk)
  for _, node in ipairs(i) do
    ys = Tree.leaf_of(node,row).ys
    for j = 1, nk do
      h[j] = h[j] + (ys.has[j] / ys.n / w) end end
  return h end

function Forest.votes(i,rows,y)
  return map(rows,function(row)
    return {y(row), Forest.vote(i,row)} end) end

function Forest.predict(i,row)
  local s,mid = 0, i[1] and i[1].ys.nk and Counts.mid or Num.mid
  for _, node in ipairs(i) do s = s + mid(Tree.leaf_of(node,row).ys) end
  return s / #i end

-- AUC --------------------------------------------------------------------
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

return _ENV
