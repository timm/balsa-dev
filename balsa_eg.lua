-- vim: set ts=2 sw=2 sts=2 et cc=75:
-- balsa_eg: replay recorded folds through balsa.lua, as tree_eg.py does
-- for tree.py. A dat line is data|scores|secs|test row ids (0-based csv
-- rows), so every learner meets the same split. One tree, then thirty.
-- (c) 2026 Tim Menzies <timm@ieee.org>, MIT license
--
-- usage: luajit balsa_eg.lua --replay    F.dat   classification AUCs
--        luajit balsa_eg.lua --regreplay F.dat   regression MAE
local b = require "balsa"
local the,Tbl,Forest,Col = b.the, b.Tbl, b.Forest, b.Col
local fmt = string.format
local ARMS = {{1,false}, {30,true}}             -- trees, rf

local function root(sub)
  return os.getenv("MOOT" .. sub:upper()) or "~/gits/moot/" .. sub end

local function say(s)  io.write(s,"\n"); io.flush() end

-- Call fn(set, tb, test, train, ids) for each recorded fold. Tbl keeps
-- rows last-first, so csv row x is tb.rows[#tb.rows - x].
local function folds(dat,dir,fn)
  local name,tb,f,ids,n,test,train,held,row
  for line in io.lines(dat) do
    if line:sub(1,1) ~= "#" then
      f, ids = line:match("^(.-)|.-|.-|(.-)%s*$")
      if f ~= name then
        name, tb = f, Tbl(b.csv(dir .. "/" .. f .. ".csv")) end
      n, test, train, held = #tb.rows, {}, {}, {}
      for x in ids:gmatch("%d+") do
        row = tb.rows[n - tonumber(x)]
        test[#test + 1], held[row] = row, true end
      for _, r in ipairs(tb.rows) do
        if not held[r] then train[#train + 1] = r end end
      fn(f,tb,test,train,ids) end end end

local function timed(fn)
  local out,secs,t0 = {}, {}
  for k, arm in ipairs(ARMS) do
    the.trees, the.rf = arm[1], arm[2]
    t0 = os.clock()
    out[k] = fn()
    secs[k] = os.clock() - t0 end
  return out, secs end

local function replay(dat)
  say("#1:q16 n30 ")
  folds(dat,root("classify"),function(f,tb,test,train,ids)
    local at,y,out,secs = tb.cols.klass.at
    y = function(row) return row.labels[at] end
    out, secs = timed(function()
      return b.aucs(Forest(tb,train,y):votes(test,y)) end)
    say(fmt("%s|%.3f %.3f |%.3f %.3f |%s ",f,out[1],out[2],
            secs[1],secs[2],ids)) end) end

local function goalcol(tb)  -- the class, else the first goal in the file
  local col = tb.cols.klass
  if col then return col end
  for _, c in ipairs(tb.cols.y) do
    if not col or c.at < col.at then col = c end end
  return col end

local function mean(t)
  local s = 0
  for _, v in ipairs(t) do s = s + v end
  return s / math.max(1,#t) end

local function mae(want,got)
  local t = {}
  for j, w in ipairs(want) do t[j] = math.abs(w - got[j]) end
  return mean(t) end

local function isopt(dat)   -- optimize sets have a "/" in their name
  for line in io.lines(dat) do
    if line:sub(1,1) ~= "#" then
      return line:match("^(.-)|"):find("/",1,true) end end end

local function regreplay(dat)
  say("#1:reg n30:reg mean ")
  folds(dat,root(isopt(dat) and "optimize" or "regression"),
    function(f,tb,test,train,ids)
      local at,keep,want,ok,base,y,mu,out,secs = goalcol(tb).at,
                                                 {}, {}, {}, {}
      y = function(row) return row[at] end
      for _, r in ipairs(test) do
        if y(r) ~= "?" then
          keep[#keep + 1], want[#want + 1] = r, y(r) end end
      for _, r in ipairs(train) do
        if y(r) ~= "?" then ok[#ok + 1] = y(r) end end
      out, secs = timed(function()
        local fr,got = Forest(tb,train,y,Col), {}
        for j, r in ipairs(keep) do got[j] = fr:predict(r) end
        return mae(want,got) end)
      mu = mean(ok)
      for j = 1, #keep do base[j] = mu end
      say(fmt("%s|%.4g %.4g %.4g |%.3f %.3f |%s ",f,out[1],out[2],
              mae(want,base),secs[1],secs[2],ids)) end) end

b.srand(the.seed)
if     arg[1] == "--replay"    and arg[2] then replay(arg[2])
elseif arg[1] == "--regreplay" and arg[2] then regreplay(arg[2])
else print("usage: luajit balsa_eg.lua --replay|--regreplay F.dat") end
