-- vim: set ts=2 sw=2 sts=2 et cc=75:
local help = [[
Paper actions (balsa_paper.lua):
  --replay F.dat        classification AUCs on recorded folds
  --regreplay F.dat     regression MAE on recorded folds
  --optimize SETS       active learning on moot/optimize sets
                        (comma list, or .txt files of names)
]]
-- The paper's rigs: replays of recorded folds, and the active-learning
-- study. Not shipped; balsa.lua and balsa_eg.lua are. Names not found
-- here come from balsa_eg, then balsa. Style: see CONTRIBUTE.md.
-- usage: luajit balsa_paper.lua [options] [actions]
-- (c) 2026 Tim Menzies <timm@ieee.org>, MIT license
local e = require "balsa_eg"
local _ENV = setmetatable({},{__index = e})
if setfenv then setfenv(1,_ENV) end

local fmt = string.format
e.help = e.help .. "\n" .. help         -- -h shows both; cli parses both

-- Paper actions are not tests: rawset skips eg's EGS list.
local function action(s,fn)  rawset(eg,s,fn) end

function root(s)
  return os.getenv("MOOT" .. s:upper()) or "~/gits/moot/" .. s end

-- Replays ---------------------------------------------------------------
-- A dat line is data|scores|secs|test row ids (0-based csv rows), so
-- every learner meets the same split. One tree, then thirty (ARMS).
-- Call fn(set, tb, test, train, ids) for each recorded fold. Tbl keeps
-- rows last-first, so csv row x is tb.rows[#tb.rows - x].
function folds(dat,dir,fn)
  local name,tb,s,ids,n,test,train,held
  for line in io.lines(dat) do
    if line:sub(1,1) ~= "#" then
      s, ids = line:match("^(.-)|.-|.-|(.-)%s*$")
      if s ~= name then
        name, tb = s, Tbl(csv(dir .. "/" .. s .. ".csv")) end
      n, test, train, held = #tb.rows, {}, {}, {}
      for x in ids:gmatch("%d+") do
        held[push(test,tb.rows[n - tonumber(x)])] = true end
      for _, row in ipairs(tb.rows) do
        if not held[row] then train[#train + 1] = row end end
      fn(s,tb,test,train,ids) end end end

function timed(fn)
  local out,secs,t0 = {}, {}
  for k, arm in ipairs(ARMS) do
    the.trees, the.rf = arm[1], arm[2]
    t0 = os.clock()
    out[k] = fn()
    secs[k] = os.clock() - t0 end
  return out, secs end

function isopt(dat)   -- optimize sets have a "/" in their name
  for line in io.lines(dat) do
    if line:sub(1,1) ~= "#" then
      return line:match("^(.-)|"):find("/",1,true) end end end

action("--replay", function(dat)
  say("#1:q16 n30 ")
  folds(dat,root("classify"),function(s,tb,test,train,ids)
    local at,y,out,secs = tb.cols.klass.at
    y = function(row) return row.labels[at] end
    out, secs = timed(function()
      return aucs(Forest(tb,train,y):votes(test,y)) end)
    say(fmt("%s|%.3f %.3f |%.3f %.3f |%s ",s,out[1],out[2],
            secs[1],secs[2],ids)) end) end)

action("--regreplay", function(dat)
  say("#1:reg n30:reg mean ")
  folds(dat,root(isopt(dat) and "optimize" or "regression"),
    function(s,tb,test,train,ids)
      local at,y,out,secs = goalcol(tb).at
      y = function(row) return row[at] end
      out, secs = timed(function()
        return {regscore(tb,train,test,y)} end)
      say(fmt("%s|%.4g %.4g %.4g |%.3f %.3f |%s ",s,out[1][1],
              out[2][1],out[1][2],secs[1],secs[2],ids)) end) end)

-- Optimize --------------------------------------------------------------
-- Spend the.budget labels (balsa's acquire), then the.check of them on
-- the top of a held-out test set, ranked by the nearest labelled
-- neighbour (byKnn) or a tree/forest fit to the labelled rows. One win
-- per ranker, higher is better. The leak line: inference sees only the
-- LABELLED rows; the disty oracle and the grader may use every row's y.
-- Lua shuffles with Park-Miller, Python with Mersenne, so folds differ
-- from active.py's; the twins agree statistically, not byte-for-byte.
function byTrees(trees,rf)          -- a forest fit to the labelled rows
  return function(tb,both)
    local t,m,f = {both.cols.names}
    for _, r in ipairs(both.rows) do push(t,r) end
    m = Tbl(t)
    the.trees, the.rf = trees, rf
    f = Forest(m,m.rows,function(r) return m:disty(r) end,Col)
    return function(r) return f:predict(r) end end end

function byRand()                   -- floor: rank the holdout randomly
  return function() return rand(2 ^ 24) end end

RANKERS = {{"knn",byKnn}, {"b1",byTrees(1,false)},
           {"b30",byTrees(30,true)}, {"rand",byRand}}

function scorer(tb,y)               -- 0..100 against the table's best
  local ys,lo,mu = map(tb.rows,y), math.huge, 0
  for _, v in ipairs(ys) do lo = math.min(lo,v); mu = mu + v end
  mu = mu / #ys
  return function(row)
    return 100 * (1 - (y(row) - lo) / (mu - lo + 1e-32)) end end

function optimize(tb,train,test,rank,smart)
  local y,both,key,top,got
  y = function(r) return tb:disty(r) end
  both = acquire(tb,y,the.warm,the.budget - the.check,smart)
  key = rank(tb,both)
  top = map(test,function(r) return {key(r), r} end)
  table.sort(top,function(p,q) return p[1] < q[1] end)
  got = top[1][2]
  for j = 2, math.min(the.check,#top) do
    if y(top[j][2]) < y(got) then got = top[j][2] end end
  return scorer(tb,y)(got) end

-- m x n folds from the shared rand (not balsa_eg's private xval).
function optfolds(rows,m,n)
  local out,u,train,test = {}
  for _ = 1, m do
    u = shuffle(rows)
    for kf = 0, n - 1 do
      train, test = {}, {}
      for j, row in ipairs(u) do
        push((j - 1) % n == kf and test or train,row) end
      push(out,{train,test}) end end
  return out end

-- Env ARMS (default knn,b1,b30,rand) and ACQS ("ar": acquire smart,
-- random) pick the arms. Prints %folds and %secs lines per set and arm.
function optimizeall(sets)
  local want,acqs,dir,tb,got,sec,arm,t0,w = {}
  for s in (os.getenv("ARMS") or "knn,b1,b30,rand"):gmatch("[^,]+") do
    want[s] = true end
  acqs, dir = os.getenv("ACQS") or "ar", root("optimize")
  for _, f in ipairs(sets) do
    tb = Tbl(csv(dir .. "/" .. f .. ".csv"))
    got, sec = {}, {}
    srand(the.seed)
    for fi, fold in ipairs(optfolds(tb.rows,5,2)) do
      for _, aq in ipairs{{"a",true}, {"r",false}} do
        if acqs:find(aq[1]) then
          for _, rk in ipairs(RANKERS) do
            if want[rk[1]] then
              arm = aq[1] .. "." .. rk[1]
              got[arm], sec[arm] = got[arm] or {}, sec[arm] or {}
              srand(the.seed + fi - 1)    -- same pool for every arm
              t0 = os.clock()
              push(got[arm],optimize(tb,fold[1],fold[2],rk[2],aq[2]))
              push(sec[arm],os.clock() - t0) end end end end end
    for _, aq in ipairs{"a","r"} do
      for _, rk in ipairs(RANKERS) do
        arm = aq .. "." .. rk[1]
        if got[arm] then
          w = map(got[arm],function(x) return fmt("%.1f",x) end)
          say("%folds " .. f .. " " .. arm .. " " .. table.concat(w," "))
          w = map(sec[arm],function(x) return fmt("%.4f",x) end)
          say("%secs " .. f .. " " .. arm .. " " .. table.concat(w," "))
          end end end end end

-- "a,b" or "names.txt": a .txt file holds one set name per line.
function expand(s)
  local out = {}
  for a in (s or "misc/auto93,config/SS-A"):gmatch("[^,%s]+") do
    if a:find("%.txt$") then
      for line in io.lines(a) do
        local name = line:match("^%s*(%S+)")
        if name then push(out,name) end end
    else push(out,a) end end
  return out end

action("--optimize", function(s)  optimizeall(expand(s)) end)

if arg and arg[0] and arg[0]:match("balsa_paper") then cli(arg) end
return _ENV
