-- vim: set ts=2 sw=2 sts=2 et cc=75:
-- active.lua: active learning for optimization; active.py in Lua.
-- Spend a label budget to find a good row: warm-start W random
-- labels, acquire B-C more chasing the best/rest boundary, then
-- spend C labels checking the top of a held-out test set, ranked by
-- the nearest labelled neighbour (1nn) or a tree/forest fit to the
-- labelled rows. One win per ranker, higher is better.
-- The leak line: inference sees only the LABELLED rows. The disty
-- oracle and the win grader may use every row's y -- the price of a
-- label and the scale of the score, never a feature.
-- Lua shuffles with Park-Miller, Python with Mersenne, so folds
-- differ and twins agree statistically, not byte-for-byte.
-- usage: luajit active.lua [set ...]   moot/optimize sets > a table
-- (c) 2026 Tim Menzies <timm@ieee.org>, MIT license
local b = require "balsa"
local the, Tbl, Col, csv, Forest = b.the, b.Tbl, b.Col, b.csv, b.Forest
local srand, rand, shuffle = b.srand, b.rand, b.shuffle
local push, map = b.push, b.map
local min, max, abs, floor = math.min, math.max, math.abs, math.floor

the.warm, the.budget, the.check, the.pool = 4, 50, 5, 256
the.bexp = .5                       -- best holds n^bexp of both
the.p = 2                           -- Minkowski exponent for distx

-- Extends balsa: incremental tables, centroids, x-distance ----------
function b.NUM.add(i,v,  inc,d)     -- adds a remove guard to balsa's
  if v == "?" then return end
  inc = inc or 1
  i.n = i.n + inc
  if i.n <= 0 then i.n, i.mu, i.m2 = 0, 0, 0; return end
  d = v - i.mu
  i.mu = i.mu + inc * d / i.n
  i.m2 = max(0,i.m2 + inc * d * (v - i.mu)) end

function b.SYM.mid(i,  best,most)   -- mode, ties broken on the name
  most = -1
  for v, c in pairs(i.has) do
    if c > most or (c == most and tostring(v) < tostring(best)) then
      best, most = v, c end end
  return best end

function b.TBL.add(i,row,  inc,j)
  inc = inc or 1
  i._mids = nil
  if inc > 0 then push(i.rows,row)
  else for at, r in ipairs(i.rows) do
         if r == row then j = at; break end end
       table.remove(i.rows,j) end
  for _, col in ipairs(i.cols.all) do col:add(row[col.at],inc) end
  return row end

function mids(tb)                   -- cached centroid; add() zaps it
  tb._mids = tb._mids or map(tb.cols.all,
                             function(col) return col:mid() end)
  return tb._mids end

function gap(col,a,z)               -- 0..1 gap in one column; ? is far
  if a == "?" and z == "?" then return 1 end
  if not col.isnum then return a ~= z and 1 or 0 end
  a = a ~= "?" and col:norm(a) or (col:norm(z) < .5 and 1 or 0)
  z = z ~= "?" and col:norm(z) or (a < .5 and 1 or 0)
  return abs(a - z) end

function distx(tb,row,point,  d,n)  -- Minkowski over tb's x columns
  d, n = 0, 0
  for _, col in ipairs(tb.cols.x) do
    d = d + gap(col,row[col.at],point[col.at]) ^ the.p
    n = n + 1 end
  return (d / max(n,1)) ^ (1 / the.p) end

-- Acquire ------------------------------------------------------------
function label(both,best,rest,row,y,  worst)
  both:add(best:add(row))
  while #best.rows > floor((#both.rows) ^ the.bexp) do
    worst = best.rows[1]
    for _, r in ipairs(best.rows) do
      if y(r) > y(worst) then worst = r end end
    best:add(rest:add(worst),-1) end end

function acquire(tb,y,warm,budget,smart,  pool,head,both,best,rest)
  pool = shuffle(tb.rows)
  for j = #pool, the.pool + 1, -1 do pool[j] = nil end
  head = {tb.cols.names}
  both, best, rest = Tbl(head), Tbl(head), Tbl(head)
  for _ = 1, warm do
    label(both,best,rest,table.remove(pool),y) end
  while #both.rows < budget and #pool > 0 do
    if smart then                   -- key once per row, as python does
      local bm, rm = mids(best), mids(rest)
      local dec = map(pool,function(r)
        return {distx(both,r,rm) - distx(both,r,bm), r} end)
      table.sort(dec,function(p,q) return p[1] < q[1] end)
      for j, pr in ipairs(dec) do pool[j] = pr[2] end end
    label(both,best,rest,table.remove(pool),y) end
  return both, best, rest end

-- Test-set rankers: (tb,both) -> a key over test rows -----------------
function byKnn(tb,both,  xy)        -- the d2h of the nearest neighbour
  xy = map(both.rows,function(r) return {r, tb:disty(r)} end)
  return function(r,  bd,by,d)
    bd = math.huge
    for _, p in ipairs(xy) do
      d = distx(both,r,p[1])
      if d < bd or (d == bd and p[2] < by) then bd, by = d, p[2] end end
    return by end end

function byTrees(trees,rf)          -- a forest fit to the labelled rows
  return function(tb,both,  t,m,f)
    t = {both.cols.names}
    for _, r in ipairs(both.rows) do push(t,r) end
    m = Tbl(t)
    the.trees, the.rf = trees, rf
    f = Forest(m,m.rows,function(r) return m:disty(r) end,Col)
    return function(r) return f:predict(r) end end end

function byRand(tb,both)            -- floor: rank the holdout randomly
  return function(r) return rand(2 ^ 24) end end

RANKERS = {{"knn",byKnn}, {"b1",byTrees(1,false)},
           {"b30",byTrees(30,true)}, {"rand",byRand}}

-- Optimize -------------------------------------------------------------
function scorer(tb,y,  ys,lo,mu)    -- 0..100 against the table's best
  ys = map(tb.rows,y)
  lo, mu = math.huge, 0
  for _, v in ipairs(ys) do lo = min(lo,v); mu = mu + v end
  mu = mu / #ys
  return function(row)
    return 100 * (1 - (y(row) - lo) / (mu - lo + 1e-32)) end end

function optimize(tb,train,test,rank,smart,  y,both,key,top,got)
  y = function(r) return tb:disty(r) end
  both = acquire(tb,y,the.warm,the.budget - the.check,smart)
  key = rank(tb,both)
  top = map(test,function(r) return {key(r), r} end)
  table.sort(top,function(p,q) return p[1] < q[1] end)
  got = top[1][2]
  for j = 2, min(the.check,#top) do
    if y(top[j][2]) < y(got) then got = top[j][2] end end
  return scorer(tb,y)(got) end

-- Rig ------------------------------------------------------------------
function xval(rows,m,n,  folds,u,train,test)
  folds = {}
  for _ = 1, m or 5 do
    u = shuffle(rows)
    for kf = 0, (n or 2) - 1 do
      train, test = {}, {}
      for j, row in ipairs(u) do
        push((j - 1) % (n or 2) == kf and test or train,row) end
      push(folds,{train,test}) end end
  return folds end

WANT = {}
for w in (os.getenv("ARMS") or "knn,b1,b30,rand"):gmatch("[^,]+") do
  WANT[w] = true end
ACQS = os.getenv("ACQS") or "ar"

function run(sets,  root,tb,got,sec,folds,arm,t0,w)
  root = os.getenv("MOOTOPT") or "~/gits/moot/optimize"
  for _, f in ipairs(sets) do
    tb = Tbl(csv(root .. "/" .. f .. ".csv"))
    got, sec = {}, {}
    srand(the.seed)
    folds = xval(tb.rows)
    for fi, fold in ipairs(folds) do
      for _, aq in ipairs{{"a",true}, {"r",false}} do
        if ACQS:find(aq[1]) then
          for _, rk in ipairs(RANKERS) do
            if WANT[rk[1]] then
              arm = aq[1] .. "." .. rk[1]
              got[arm] = got[arm] or {}
              sec[arm] = sec[arm] or {}
              srand(the.seed + fi - 1)    -- same pool for every arm
              t0 = os.clock()
              push(got[arm],optimize(tb,fold[1],fold[2],rk[2],aq[2]))
              push(sec[arm],os.clock() - t0) end end end end end
    for _, aq in ipairs{"a","r"} do
      for _, rk in ipairs(RANKERS) do
        arm = aq .. "." .. rk[1]
        if got[arm] then
          w = map(got[arm],function(x)
                return string.format("%.1f",x) end)
          print("%folds " .. f .. " " .. arm .. " " ..
                table.concat(w," "))
          w = map(sec[arm],function(x)
                return string.format("%.4f",x) end)
          print("%secs " .. f .. " " .. arm .. " " ..
                table.concat(w," "))
          io.flush() end end end end end

function expand(args,  out)
  out = {}
  for _, a in ipairs(args) do
    if a:find("%.txt$") then
      for line in io.lines(a) do
        local s = line:match("^%s*(%S+)")
        if s then push(out,s) end end
    else push(out,a) end end
  return out end

local sets = expand(arg)
if #sets == 0 then sets = {"misc/auto93", "config/SS-A"} end
srand(the.seed)
run(sets)
