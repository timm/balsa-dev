-- vim: set ts=2 sw=2 sts=2 et cc=75:
local help = [[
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
-- Sections read in exposition order: CONFIG (the help string is the
-- settings), DATA (rows arrive), LABELS (everything becomes a small
-- int, once), HOT PATH (where the milliseconds live), GROW (trees,
-- then forests), SUMMARIES (what Nums and Syms know), ACQUIRE
-- (active learning), then the utilities.
local _ENV = setmetatable({},{__index = _G or _ENV})
if setfenv then setfenv(1,_ENV) end

local floor, ceil, sqrt, abs = math.floor, math.ceil, math.sqrt, math.abs
local max, min, log, exp  = math.max, math.min, math.log, math.exp
local huge, LOG2 = math.huge, math.log(2)

-- CONFIG -------------------------------------------------------------------
-- The help string is the config: every --key=value is a default.
function coerce(s)
  return tonumber(s) or s=="true" or (s~="false" and s) end

function settings(txt)
  local u = {}
  for k, v in txt:gmatch("%-%-(%w+)=(%S+)") do u[k] = coerce(v) end
  return u end

_ENV.help, the = help, settings(help)

-- DATA ---------------------------------------------------------------------
-- Csv rows arrive. The header names the columns: Uppercase first
-- letter = Num, else Sym. Last char: + or - a goal, ! the class,
-- X skip. "?" cells are unknown, in every column, everywhere.
-- (Columns summarize what they see; their add/mid/div are later,
-- in SUMMARIES. Lua binds names at call time, so order is free.)
function new(mt,t)  mt.__index = mt; return setmetatable(t,mt) end

COL, TBL, TREE, FOREST = {}, {}, {}, {}
NUM, SYM = new(COL,{}), new(COL,{})   -- methods missing here: see COL

-- Like the config, a cell's "true"/"false" become booleans (no
-- Num column anywhere in moot holds one; Syms count any value).
function thing(v)  return coerce(v:match("^%s*(.-)%s*$")) end

function csv(file)
  local u,s = {}
  file = file:gsub("^~",os.getenv("HOME"))
  for line in io.lines(file) do
    s = line:gsub("\r",""):match("^%s*(.-)%s*$")
    if s ~= "" then push(u,map((s .. ","):gmatch("(.-),"),thing)) end end
  return u end

function Col(  txt,at)
  txt, at = txt or "N", at or 0
  return (txt:match("^%u") and Num or Sym)(txt,at) end

-- A numeric column, or a numeric target. Its labels are bin
-- boundaries. Name ends in "-": a goal to minimize.
function Num(txt,at)
  return new(NUM,{at=at, txt=txt, n=0, isnum=true, all=0, squares=0,
                  goal=txt:sub(-1) == "-" and 0 or 1}) end

-- A symbolic column, or a classifier's target. Its labels are its
-- commonest values.
function Sym(txt,at)  return new(SYM,{at=at, txt=txt, n=0, has={}}) end

local GOAL = {["+"]=true, ["-"]=true, ["!"]=true}  -- a name's last char

function Cols(names)
  local all,x,y,klass,col,s = {}, {}, {}, nil
  for at, txt in ipairs(names) do all[at] = Col(txt,at) end
  for j = #all, 1, -1 do
    col = all[j]
    s = col.txt:sub(-1)
    if s == "!" then klass = col end
    if s ~= "X" then push(GOAL[s] and y or x,col) end end
  return {names=names, all=all, x=x, y=y, klass=klass} end

function Tbl(rows)
  local i = new(TBL,{cols=Cols(rows[1]), rows={}})
  for j = #rows, 2, -1 do push(i.rows,rows[j]) end
  for _, col in ipairs(i.cols.all) do
    for _, row in ipairs(i.rows) do col:add(row[col.at]) end end
  i:labelall()
  return i end

-- Add (inc=1) or remove (inc=-1) one row.
function TBL.add(i,row,  inc)
  inc = inc or 1
  if inc > 0 then push(i.rows,row)
  else for at, r in ipairs(i.rows) do
         if r == row then table.remove(i.rows,at); break end end end
  for _, col in ipairs(i.cols.all) do col:add(row[col.at],inc) end
  return row end

-- LABELS -------------------------------------------------------------------
-- A row IS its csv cells (numeric indexes), plus one named field:
-- labels, its label per labelled column. ONE convention, set once
-- at load: every counted thing is a small int -- x cells get bin #s
-- (Syms: the nbins-1 commonest values, plus one bin for the rest;
-- Nums: borders 1..nbins), class cells get 1..nk, and "?" is -1,
-- everywhere. Each col's legend is its .labels. So, after load, the
-- hot loops only ever walk arrays by small ints: a row's bin indexes
-- the summary pool (COL.bins), and its class indexes class counts.
function bisect(t,v,  le)
  local lo,hi,mid,below = 1, #t + 1
  while lo < hi do
    mid = floor((lo + hi) / 2)
    below = le and t[mid] <= v or (not le and t[mid] < v)
    if below then lo = mid + 1 else hi = mid end end
  return lo - 1 end

function keys_by_count(counts,  n)
  local u = {}
  for k in pairs(counts) do push(u,k) end
  u = keysort(u,function(k) return -counts[k] end,true)
  for j = #u, (n or #u) + 1, -1 do u[j] = nil end
  return u end

function NUM.labels_for(i,n,rows)
  local u,vs,v,last = {}, {}
  for _, row in ipairs(rows) do
    v = row[i.at]
    if v ~= "?" then push(vs,v) end end
  if #vs == 0 then return u end
  sort(vs)
  for j = 0, n - 1 do
    v = vs[1 + floor(j * #vs / n)]
    if v ~= last then last = push(u,v) end end
  return u end

function SYM.labels_for(i,n)  return keys_by_count(i.has,n and n - 1) end

function NUM.label(i,v)  return max(1,bisect(i.labels,v,true)) end

function SYM.label(i,v)
  for j, label in ipairs(i.labels) do
    if label == v then return j end end
  return #i.labels + 1 end

function tolabel(col,v)  return v == "?" and -1 or col:label(v) end

function TBL.labelcols(i)
  local klass,cols = i.cols.klass, {}
  for j, col in ipairs(i.cols.x) do
    col.labels = col:labels_for(the.nbins,i.rows)
    cols[j] = col end
  i.nk = 0
  if klass and not klass.isnum then
    klass.labels = klass:labels_for()
    push(cols,klass)
    i.nk = #klass.labels end
  return cols end

function TBL.labelall(i)
  local cols = i:labelcols()
  for _, row in ipairs(i.rows) do
    row.labels = {}
    for _, col in ipairs(cols) do
      row.labels[col.at] = tolabel(col,row[col.at]) end end end

-- HOT PATH -----------------------------------------------------------------
-- Where the milliseconds live. Every trick here kept its job by
-- measurement; the receipts are in the comments.

-- Fill bins, per label of this column, with summaries of its rows'
-- targets; return two empty spares (seen, rest). Summaries are reset
-- and reused, never rebuilt: millions are needed, and fresh tables
-- here ran 3.6 times slower (abalone.csv, luajit, 2026-12-03). One
-- extra bin holds symbols outside the retained labels.
function COL.bins(i,rows,targets,mk,bins)
  local last,b = #i.labels
  for j = 1, last + 3 do
    if bins[j] then bins[j]:reset() else bins[j] = mk() end end
  for j, row in ipairs(rows) do
    b = row.labels[i.at]
    if b > 0 then bins[b]:add(targets[j]) end end
  return bins[last+2], bins[last+3] end

-- Totals add and subtract exactly; folding mean/sd instead ran
-- 20% slower on plain-lua regression (abalone, 2026-12-02).
function NUM.fold(i,num,inc,u)
  u.n       = i.n + inc * num.n
  u.all     = i.all + inc * num.all
  u.squares = i.squares + inc * num.squares
  if u.n <= 0 then u:reset() end
  return u end

-- A Sym is also the target of a classifier, counting class labels
-- (integer adds, so any key order is exact). A dedicated dense-array
-- class here ran a third faster on classification (adult.csv,
-- luajit, 2026-12-03) and 33 lines longer; less is more (git: Ys).
function SYM.fold(i,sym,inc,u)
  if u ~= i then
    u:reset()
    for v, c in pairs(i.has) do u.has[v] = c end end
  for v, c in pairs(sym.has) do
    u.has[v] = (u.has[v] or 0) + inc * c end
  u.n = i.n + inc * sym.n
  return u end

-- The resets exist for the pool: without them, COL.bins allocates.
function NUM.reset(i)  i.n, i.all, i.squares = 0, 0, 0 end

function SYM.reset(i)
  for v in pairs(i.has) do i.has[v] = nil end
  i.n = 0 end

function NUM.split_bin(i,bin,seen,rest)
  -- Move this bin from the right side to the left. Re-summarizing
  -- both sides per cut instead would be O(bins^2), not O(bins).
  return seen:fold(bin,1,seen), rest:fold(bin,-1,rest) end

function SYM.split_bin(i,bin,tmp,total)
  -- This bin against all the others; a Sym has no use for seen.
  return bin, total:fold(bin,-1,tmp) end

function xpect(a,b)  -- size-weighted spread: the score cuts must
                     -- lower; change this, change every tree
  return (a.n * a:div() + b.n * b:div()) / (a.n + b.n + 1e-32) end

-- This column's best legal cut: its bin and score, else nil.
-- One pass over rows, then a sweep over bins: scoring each cut by
-- re-reading rows instead would cost |bins| more scans per column.
function COL.cuts(i,rows,targets,mk,bins,leaf)
  local seen,rest,bin,score,left,right,s
  seen, rest = i:bins(rows,targets,mk,bins)
  for b = 1, #i.labels + 1 do rest:fold(bins[b],1,rest) end
  -- Numeric cuts shrink rest. Symbolic cuts use it as a fixed total.
  for b = 1, #i.labels do
    left, right = i:split_bin(bins[b],seen,rest)
    if leaf <= min(left.n,right.n) then
      s = xpect(left,right)
      if score == nil or s < score then bin, score = b, s end end end
  return bin, score end

function COL.goes_left(i,v,row)  -- duplicated, inlined, in
  local b = row.labels[i.at]     -- TREE.leaf_of: 6% faster there
  return b < 0 or (i.isnum and b <= v or b == v) end

function TREE.leaf_of(i,row)
  local labels,l = row.labels     -- goes_left, inlined: no calls per node
  while i.yes do
    l = labels[i.at]
    if l < 0 then i = i.yes
    elseif i.isnum then i = l <= i.v and i.yes or i.no
    else i = l == i.v and i.yes or i.no end end
  return i end

-- GROW ---------------------------------------------------------------------
-- The hot path ends here: what follows runs once per node or per
-- row, not once per bin, and none of it ever needed a trick.
-- Cut on the best column, send rows left or right, recurse; then
-- many trees, each on a random half of (capped) rows, vote.
function COL.split(i,v,rows)
  local yes,no = {}, {}
  for _, row in ipairs(rows) do
    push(i:goes_left(v,row) and yes or no,row) end
  return yes, no end

function best_cut(xcols,rows,targets,mk,bins,m,leaf)
  local best,bin,score,b,s
  for _, col in ipairs(pick(xcols,m)) do
    b, s = col:cuts(rows,targets,mk,bins,leaf)
    if b and (score == nil or s < score) then
      best, bin, score = col, b, s end end
  return best, bin end

function Tree(rows,y,xcols,mk,m,leaf,maxd,  bins,lvl)
  local targets,i,col,v,yes,no = map(rows,y)
  bins, lvl, i = bins or {}, lvl or 0, new(TREE,{ys=mk()})
  if lvl < maxd then
    col, v = best_cut(xcols,rows,targets,mk,bins,m,leaf) end
  if col then
    yes, no = col:split(v,rows)
    if min(#yes,#no) >= max(1,leaf) then
      i.col, i.v = col, v
      i.at, i.isnum = col.at, col.isnum   -- copies, for leaf_of's walk
      i.yes = Tree(yes,y,xcols,mk,m,leaf,maxd,bins,lvl + 1)
      i.no  = Tree(no,y,xcols,mk,m,leaf,maxd,bins,lvl + 1) end end
  for _, v in ipairs(targets) do i.ys:add(v) end
  return i end

-- At most n random training rows per class (regression: in all):
-- a budget, not a split. More rows bought no accuracy (see paper).
function capped(rows,y,n,  nk)
  local u,counts,b = {}, {}
  if not nk then return pick(rows,n) end
  for _, row in ipairs(shuffle(rows)) do
    b = y(row)
    counts[b] = (counts[b] or 0) + 1
    if counts[b] <= n then push(u,row) end end
  return u end

function Forest(tb,rows,y,  mk)
  -- bins: scratch summaries, shared by all this forest's trees.
  local xcols,i,bins,nk,m,cap,sample = tb.cols.x, new(FOREST,{}), {}
  nk = not mk and tb.nk                 -- no mk: classification
  i.nk, mk = nk, mk or Sym
  m = the.rf and nk and ceil(sqrt(#xcols)) or nil
  cap = nk and the.cap or the.rcap
  if cap ~= 0 then rows = capped(rows,y,cap,nk) end
  for j = 1, the.trees do
    sample = the.trees == 1 and rows or pick(rows,floor(#rows / 2))
    i[j] = Tree(sample,y,xcols,mk,m,the.leaf,the.maxd,bins) end
  return i end

function FOREST.vote(i,row)
  local u,w,ys = {}, #i
  for _, tree in ipairs(i) do
    ys = tree:leaf_of(row).ys
    for j = 1, i.nk do
      u[j] = (u[j] or 0) + ((ys.has[j] or 0) / ys.n / w) end end
  return u end

function FOREST.votes(i,rows,y)
  return map(rows,function(row)
    return {y(row), i:vote(row)} end) end

function FOREST.predict(i,row)
  local s = 0
  for _, tree in ipairs(i) do s = s + tree:leaf_of(row).ys:mid() end
  return s / #i end

-- SUMMARIES ------------------------------------------------------------------
-- What a Num knows (count, sum, sum of squares: totals add and
-- subtract exactly; mean and spread are derived), and what a Sym
-- knows (counts per value).
function NUM.add(i,v,  inc)
  if v == "?" then return end
  inc = inc or 1
  i.n = i.n + inc
  if i.n <= 0 then return i:reset() end     -- removed all
  i.all     = i.all + inc * v
  i.squares = i.squares + inc * v * v end

function SYM.add(i,v,  inc)
  if v == "?" then return end
  inc = inc or 1
  i.n = i.n + inc
  i.has[v] = (i.has[v] or 0) + inc end

function NUM.mid(i)  return i.n > 0 and i.all / i.n or 0 end

function SYM.mid(i)                         -- mode; ties go to the name
  local best,most = nil, -1
  for v, c in pairs(i.has) do
    if c > most or (c == most and tostring(v) < tostring(best)) then
      best, most = v, c end end
  return best end

function NUM.div(i)
  if i.n < 2 then return 0 end
  return sqrt(max(0,i.squares - i.all * i.all / i.n) / (i.n - 1)) end

function SYM.div(i)              -- sorted: same float sum on every lua
  local e,p = 0
  for _, k in ipairs(keys_by_count(i.has)) do
    if i.has[k] > 0 then
      p = i.has[k] / i.n
      e = e - p * log(p) end end
  return e / LOG2 end

function NUM.norm(i,v)
  local z = (v - i:mid()) / (i:div() + 1e-32)
  z = max(-3,min(3,z))
  return 1 / (1 + exp(-1.7 * z)) end

-- ACQUIRE --------------------------------------------------------------------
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

function TBL.disty(i,row)
  local d,n,v = 0, 0
  for _, col in ipairs(i.cols.y) do
    v = row[col.at]
    if v ~= "?" then
      d = d + ((col:norm(v) - col.goal) ^ 2)
      n = n + 1 end end
  return (d / max(n,1)) ^ 0.5 end

function TBL.mids(i)                        -- centroid, a fake row
  local u = {}
  for _, col in ipairs(i.cols.all) do u[col.at] = col:mid() end
  return u end

function ask(both,best,rest,row,y)       -- label row; best keeps top
  both:add(best:add(row))
  while #best.rows > floor((#both.rows) ^ the.bexp) do
    best:add(rest:add(most(best.rows,y)),-1) end end

-- The pool, re-sorted so the most promising row (nearest best,
-- furthest from rest) sits last, where pop takes it.
function ranked(pool,both,best,rest)
  local bm,rm = best:mids(), rest:mids()
  return keysort(pool,function(r)
    return distx(both,r,rm) - distx(both,r,bm) end) end

function acquire(tb,rows,y,warm,budget,smart)
  local pool,head,both,best,rest
  pool = pick(rows,the.pool)       -- train rows only: never the hold-out
  head = {tb.cols.names}
  both, best, rest = Tbl(head), Tbl(head), Tbl(head)
  for _ = 1, warm do
    ask(both,best,rest,pop(pool),y) end
  while #both.rows < budget and #pool > 0 do
    if smart then pool = ranked(pool,both,best,rest) end
    ask(both,best,rest,pop(pool),y) end
  return both, best, rest end

-- A key over test rows: the disty of the nearest labelled row.
function byKnn(tb,both)
  local xy = map(both.rows,function(r) return {r, tb:disty(r)} end)
  return function(r)
    local bd,by,d = huge
    for _, p in ipairs(xy) do
      d = distx(both,r,p[1])
      if d < bd or (d == bd and p[2] < by) then bd, by = d, p[2] end end
    return by end end

-- Utilities ------------------------------------------------------------------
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

-- n (default: all) of t, shuffled: a Fisher-Yates that stops once
-- enough things have been swapped down into the first n slots.
function pick(t,  n)
  local u,k = {}
  for j, x in ipairs(t) do u[j] = x end
  n = n and n < #u and n or #u
  for j = 1, n do
    k = j - 1 + rand(#u - j + 1)
    u[j], u[k] = u[k], u[j] end
  for j = #u, n + 1, -1 do u[j] = nil end
  return u end

-- Lists.
function push(t,x) t[1+#t]=x; return x end

function pop(t)  return table.remove(t) end

-- Over a list, or an iterator like gmatch. fn(v)=nil adds
-- nothing, so map is also select and reject.
function map(t,fn)
  local u = {}
  if type(t) == "function" then
    for v in t do u[1+#u] = fn(v) end
  else
    for _, v in ipairs(t) do u[1+#u] = fn(v) end end
  return u end

-- table.sort returns nothing; sort returns the (sorted) table.
function sort(t,fn)  table.sort(t,fn); return t end

-- A copy of t, sorted ascending on fn(item); each item keyed once.
-- tiesort: equal keys go in name order. Only for items that print
-- the same every run (strings, numbers); a table prints its address.
function keysort(t,fn,  tiesort)
  local key,u = {}, {}
  for j, v in ipairs(t) do
    key[v] = fn(v)
    u[j] = v end
  return sort(u,function(a,b)
    if tiesort and key[a] == key[b] then
      return tostring(a) < tostring(b) end
    return key[a] < key[b] end) end

-- The x in t with the biggest fn(x).
function most(t,fn)
  local u,best,s
  for _, x in ipairs(t) do
    s = fn(x)
    if best == nil or s > best then u, best = x, s end end
  return u end

return _ENV
