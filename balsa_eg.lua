-- vim: set ts=2 sw=2 sts=2 et cc=75:
local help = [[
balsa_eg: examples and tests for balsa; the fold harness
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license
usage: luajit balsa_eg.lua [options] [actions]

Other options:
  -d --data=-           csv file
  -c --cache=-          fold ids file; "-" = make folds in RAM
  -m --m=5              xval repeats
  -n --n=2              xval folds

Actions:
  -h                    show this help
  --all                 run every test, in the order written
  --makecache           print fold ids for -d (with -m -n -s)
  --run                 balsa on -d's folds (from -c, else made here)
]]
-- Style: see CONTRIBUTE.md. Names not found here come from balsa.
local b = require "balsa"
local _ENV = setmetatable({},{__index = b})
if setfenv then setfenv(1,_ENV) end

local fmt = string.format

-- Help = eg's banner, balsa's options, then eg's own options.
local head, rest = help:match("^(.-\n\n)(.*)$")
_ENV.help = head .. b.help:match("\n\n(.*)$") .. "\n" .. rest
for k, v in pairs(settings(help)) do the[k] = v end

eg = {}     -- every action and test, by its command-line name

-- Flags first (-b 8 sets the.nbins), then actions (eg[s] gets the
-- next arg). Short letters come from the help text.
function cli(t)
  local short = {}
  for s, k in _ENV.help:gmatch("(%-%a)%s+%-%-(%w+)=") do short[s] = k end
  for j, s in ipairs(t) do
    if short[s] then the[short[s]] = coerce(t[j + 1]) end
    if eg[s] then srand(the.seed); eg[s](t[j + 1]) end end end

-- Harness ---------------------------------------------------------------
-- Every learner meets the same folds. --run's arms: one tree, then
-- thirty. Paper replays (balsa_paper.lua) reuse these.
ARMS = {{1,false}, {30,true}}             -- trees, rf

function say(s)  io.write(s,"\n"); io.flush() end

function goalcol(tb)  -- the class, else the first goal in the file
  local best = tb.cols.klass
  if best then return best end
  for _, col in ipairs(tb.cols.y) do
    if not best or col.at < best.at then best = col end end
  return best end

function mean(t)
  local s = 0
  for _, v in ipairs(t) do s = s + v end
  return s / math.max(1,#t) end

function mae(want,got)
  local t = {}
  for j, v in ipairs(want) do t[j] = math.abs(v - got[j]) end
  return mean(t) end

-- The rows whose y is known, and those y values.
function known(rows,y)
  local u,vs = {}, {}
  for _, row in ipairs(rows) do
    if y(row) ~= "?" then u[#u + 1], vs[#vs + 1] = row, y(row) end end
  return u, vs end

-- MAE of a regression forest on test, then of guessing train's mean.
function regscore(tb,train,test,y)
  local forest,rows,want,mu = Forest(tb,train,y,Col)
  rows, want = known(test,y)
  mu = mean(select(2,known(train,y)))
  return mae(want,map(rows,function(row) return forest:predict(row) end)),
         mae(want,map(rows,function() return mu end)) end

-- Scoring ---------------------------------------------------------------
-- auc: how often a positive outscores a negative (ties count half).
function auc(pos,neg)
  local s = 0
  if #pos == 0 or #neg == 0 then return nil end
  table.sort(neg)
  for _, p in ipairs(pos) do
    s = s + ((bisect(neg,p) + bisect(neg,p,true)) / 2) end
  return s / (#pos * #neg) end

-- wps: {want, {share per class}} per row. One auc per class (that class
-- vs the rest), weighted by its rows, 0..100.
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
  return 100 * sum / math.max(n,1) end

-- Per class: pd (recall), pf (false alarms), prec, from each row's
-- top vote. Returns {[c] = {pd=, pf=, prec=, n=}}; 0..100.
function confusion(wps)
  local nk,out,got,best,tp,fn,fp,tn = #wps[1][2], {}
  got = map(wps,function(wp)
    best = 1
    for c = 2, nk do if wp[2][c] > wp[2][best] then best = c end end
    return best end)
  for c = 1, nk do
    tp, fn, fp, tn = 0, 0, 0, 0
    for j, wp in ipairs(wps) do
      if wp[1] == c then
        if got[j] == c then tp = tp + 1 else fn = fn + 1 end
      elseif got[j] == c then fp = fp + 1 else tn = tn + 1 end end
    out[c] = {n = tp + fn,
              pd   = 100 * tp / math.max(1,tp + fn),
              pf   = 100 * fp / math.max(1,fp + tn),
              prec = 100 * tp / math.max(1,tp + fp)} end
  return out end

-- Folds -----------------------------------------------------------------
-- A fold is a list of test row ids: 0-based, csv file order, header
-- not counted; train is every other row. Ids come from -c's cache
-- file when given, else are made here. Either way, the same ids: they
-- use their own generator (balsa's Rand), so no learner's draws can
-- move them.
function xval(size,m,n,seed)
  local draw,out,u,k,ids = Rand(seed), {}
  for _ = 1, m do
    u = {}
    for j = 1, size do u[j] = j - 1 end
    for j = size, 2, -1 do
      k = draw(j)
      u[j], u[k] = u[k], u[j] end
    for k = 1, n do
      ids = {}
      for j = k, size, n do ids[#ids + 1] = u[j] end
      table.sort(ids)
      out[#out + 1] = ids end end
  return out end

-- The cache's first line says what made it, so a stale cache fails.
function header(size)
  return fmt("#N=%d m=%d n=%d seed=%d",size,the.m,the.n,the.seed) end

function cachelines(size)
  local u = {header(size)}
  for _, ids in ipairs(xval(size,the.m,the.n,the.seed)) do
    u[#u + 1] = table.concat(ids," ") end
  return u end

function cached(file,size)
  local out,ok,ids = {}
  for line in io.lines(file) do
    if not ok then
      ok = assert(line == header(size),"stale cache: " .. file)
    else
      ids = {}
      for x in line:gmatch("%d+") do ids[#ids + 1] = tonumber(x) end
      out[#out + 1] = ids end end
  return out end

-- raw is csv()'s list: raw[1] the header, raw[x + 2] row id x.
function splits(raw)
  local size,out,all,test,train,held = #raw - 1, {}
  all = the.cache == "-" and xval(size,the.m,the.n,the.seed)
                         or cached(the.cache,size)
  for _, ids in ipairs(all) do
    test, train, held = {}, {}, {}
    for _, x in ipairs(ids) do
      test[#test + 1], held[x + 2] = raw[x + 2], true end
    for j = 2, #raw do
      if not held[j] then train[#train + 1] = raw[j] end end
    out[#out + 1] = {train,test} end
  return out end

-- Actions ---------------------------------------------------------------
eg["-h"] = function()  print(_ENV.help) end

-- Counts rows as csv() does (non-blank lines), without parsing them.
eg["--makecache"] = function()
  local n = -1
  for line in io.lines((the.data:gsub("^~",os.getenv("HOME")))) do
    if line:find("%S") then n = n + 1 end end
  for _, line in ipairs(cachelines(n)) do print(line) end end

-- One line per fold and arm, the format every learner writes:
--   learner task set rep fold metric value secs
function report(learner,task,set,j,metric,v,secs)
  say(fmt("%s %s %s %d %d %s %.4f %.4f",learner,task,set,
          math.floor((j - 1) / the.n) + 1,(j - 1) % the.n + 1,
          metric,v,secs)) end

-- Read and bin once, then every fold in RAM. Secs = fit + predict
-- (CPU), plus this fold's share of the reading and binning.
eg["--run"] = function()
  local t0,raw,tb,all,share,set,col,task,y,t1,v,base
  t0, raw = os.clock(), csv(the.data)
  tb, all = Tbl(raw), splits(raw)
  share = (os.clock() - t0) / #all
  set, col = the.data:match("([^/]+)%.csv$"), goalcol(tb)
  task = col.isnum and "reg" or "cls"       -- "Y!": a numeric class
  y = task == "cls" and function(row) return row.labels[col.at] end
                     or function(row) return row[col.at] end
  for j, fold in ipairs(all) do
    for _, arm in ipairs(ARMS) do
      the.trees, the.rf = arm[1], arm[2]
      t1 = os.clock()
      if task == "cls" then v = aucs(Forest(tb,fold[1],y):votes(fold[2],y))
      else v, base = regscore(tb,fold[1],fold[2],y) end
      report("balsa" .. arm[1],task,set,j,task == "cls" and "auc"
             or "mae",v,os.clock() - t1 + share) end
    if base then report("mean",task,set,j,"mae",base,0) end end end

-- One test, from the default settings and the seed.
function run(k)
  local ok,err
  for key, v in pairs(settings(_ENV.help)) do the[key] = v end
  srand(the.seed)
  ok, err = pcall(eg[k])
  if not ok then print("FAIL " .. k .. " " .. tostring(err)) end
  return ok end

eg["--all"] = function()
  local fails = 0
  for _, s in ipairs(EGS) do
    if not run(s) then fails = fails + 1 end end
  print(fails .. " fail(s)")
  os.exit(fails == 0 and 0 or 1) end

-- Every eg written from here on is a test; EGS keeps their order.
EGS = {}
setmetatable(eg,{__newindex = function(t,s,fn)
  rawset(t,push(EGS,s),fn) end})

-- Test data: made here, from the seed, so tests need no download.
-- Class is "yes" when A > 50; B and c are noise.
function fake(n)
  local rows,a = {{"A","B","c","klass!"}}
  for _ = 1, n do
    a = rand(100)
    rows[#rows + 1] = {a, rand(100), rand(2) == 1 and "x" or "y",
                       a > 50 and "yes" or "no"} end
  return Tbl(rows) end

-- Regression: Y- is about twice A; B is noise.
function fakereg(n)
  local rows,a = {{"A","B","Y-"}}
  for _ = 1, n do
    a = rand(100)
    rows[#rows + 1] = {a, rand(100), 2 * a + rand(5)} end
  return Tbl(rows) end

function klassof(tb)  -- unknown class: "?", which a Sym skips
  local at = tb.cols.klass.at
  return function(row)
    local b = row.labels[at]
    return b > 0 and b or "?" end end

function halves(rows)
  local u,v = {}, {}
  for j, row in ipairs(rows) do push(j % 2 == 0 and u or v,row) end
  return u, v end

-- Tests, in the order balsa.lua explains things -------------------------
eg["--coerce"] = function()
  assert(coerce("8") == 8 and coerce("true") == true
         and coerce("false") == false and coerce("abc") == "abc")
  print("coerce: numbers, booleans, strings") end

eg["--settings"] = function()
  local u = settings("  -x --xx=3  doc\n  -y --yy=false")
  assert(u.xx == 3 and u.yy == false)
  print("settings: every --key=value becomes a default") end

eg["--col"] = function()
  assert(Col("Age").isnum and not Col("job").isnum)
  print("col: uppercase first letter = Num, else Sym") end

eg["--num"] = function()
  local num = Num("Age")
  for _, v in ipairs{2,4,4,4,5,5,7,9} do num:add(v) end
  num:add("?")
  assert(num:mid() == 5 and math.abs(num:div() - 2.138) < 0.001
         and num.n == 8)
  print(fmt("num: mean %g, sd %.3f, ? skipped",num:mid(),num:div())) end

eg["--goal"] = function()
  assert(Num("Price-").goal == 0 and Num("Mpg+").goal == 1)
  print("goal: names ending in - are minimized") end

eg["--norm"] = function()
  local num = Num("A")
  for v = 1, 100 do num:add(v) end
  assert(math.abs(num:norm(num:mid()) - .5) < 1e-9
         and num:norm(10) < num:norm(90)
         and num:norm(1e9) == num:norm(1e10))
  print("norm: mean -> 0.5, rising, clipped at 3 sd") end

eg["--numfold"] = function()
  local a,c,all,u = Num("A"), Num("A"), Num("A")
  for v = 1, 5  do a:add(v);  all:add(v) end
  for v = 6, 10 do c:add(v);  all:add(v) end
  u = a:fold(c,1,Num("A"))
  assert(math.abs(u:mid() - all:mid()) < 1e-9
         and math.abs(u:div() - all:div()) < 1e-9
         and math.abs(all:fold(c,-1,Num("A")):div() - a:div()) < 1e-9)
  print("numfold: adding then removing a summary is exact") end

eg["--numlabels"] = function()
  local num,rows = Num("A",1), {}
  for v = 1, 100 do rows[v] = {v} end
  num.labels = num:labels_for(4,rows)
  assert(#num.labels == 4 and num:label(1) == 1
         and num:label(100) == 4 and num:label(30) <= num:label(70))
  print("numlabels: 4 bins, labels rise with values") end

eg["--sym"] = function()
  local sym = Sym("job")
  for _, v in ipairs{"a","a","b","b","?"} do sym:add(v) end
  assert(sym.n == 4 and math.abs(sym:div() - 1) < 1e-9)
  print("sym: two equal values = 1 bit") end

eg["--symlabels"] = function()
  local sym = Sym("job")
  for _, v in ipairs{"a","b","b","c","c","c"} do sym:add(v) end
  sym.labels = sym:labels_for(3)
  assert(sym.labels[1] == "c" and sym.labels[2] == "b"
         and sym:label("a") == 3 and sym:label("zz") == 3)
  print("symlabels: commonest first; the rest share one label") end

eg["--symfold"] = function()
  local a,u = Sym()
  for _, v in ipairs{1,1,2,2} do a:add(v) end
  u = a:fold(a,-1,Sym())
  assert(a:mid() == 1 and math.abs(a:div() - 1) < 1e-9 and u.n == 0)
  print("symfold: class counts; folding a Sym out empties it") end

eg["--cols"] = function()
  local c = Cols{"Age","job","Price-","Mpg+","idX","klass!"}
  assert(#c.x == 2 and #c.y == 3 and c.klass.txt == "klass!"
         and c.all[3].isnum and not c.all[2].isnum)
  print("cols: x, y, class, and X skipped") end

eg["--tbl"] = function()
  local tb,row = Tbl{{"A","job"},{1,"a"},{"?","b"},{3,"?"}}
  row = tb.rows[2]                         -- Tbl keeps rows last-first
  assert(#tb.rows == 3 and tb.cols.all[1].n == 2
         and row.labels[1] == -1)
  print("tbl: rows in, columns summarized, ? labelled -1") end

eg["--tbladd"] = function()
  local tb,row,before,after = Tbl{{"A","job"},{1,"a"},{3,"b"}}
  row = tb:add({5,"b"})
  before = #tb.rows == 3 and tb.cols.all[1]:mid() == 3
           and tb:mids()[2] == "b"
  tb:add(row,-1)
  after = #tb.rows == 2 and tb.cols.all[1]:mid() == 2
  assert(before and after)
  print("tbladd: add then remove a row; mids follow") end

eg["--disty"] = function()
  local tb,good,bad = Tbl{{"Price-","Mpg+"},{10,40},{50,20},{30,30}}
  for _, row in ipairs(tb.rows) do
    if row[1] == 10 then good = row end
    if row[1] == 50 then bad = row end end
  assert(tb:disty(good) < tb:disty(bad))
  print(fmt("disty: cheap+fast %.2f < dear+slow %.2f",
            tb:disty(good),tb:disty(bad))) end

eg["--split"] = function()
  local tb,col,yes,no = fake(100)
  col = tb.cols.all[1]
  yes, no = col:split(2,tb.rows)
  assert(#yes + #no == 100 and #yes > 0 and #no > 0)
  print(fmt("split: %d left, %d right, none lost",#yes,#no)) end

eg["--bestcut"] = function()
  local tb,y,col = fake(200)
  y = klassof(tb)
  col = best_cut(tb.cols.x,tb.rows,map(tb.rows,y),
                 Sym,{},nil,2)
  assert(col.txt == "A")
  print("bestcut: picks the one column that matters") end

eg["--tree"] = function()
  local tb,y,tree,wrong = fake(200)
  y = klassof(tb)
  tree = Tree(tb.rows,y,tb.cols.x,Sym,
              nil,2,30)
  wrong = 0
  for _, row in ipairs(tb.rows) do
    if tree:leaf_of(row).ys:mid() ~= y(row) then wrong = wrong + 1 end end
  assert(wrong <= 4)
  print(fmt("tree: fits its own data, %d of 200 wrong",wrong)) end

eg["--capped"] = function()
  local tb,y,kept,n = fake(200)
  y = klassof(tb)
  kept, n = capped(tb.rows,y,10,tb.nk), {0,0}
  for _, row in ipairs(kept) do n[y(row)] = n[y(row)] + 1 end
  assert(n[1] == 10 and n[2] == 10)
  print("capped: at most 10 rows per class") end

eg["--vote"] = function()
  local tb,y,forest,worst,s = fake(100)
  y = klassof(tb)
  forest, worst = Forest(tb,tb.rows,y), 0
  for _, row in ipairs(tb.rows) do
    s = 0
    for _, p in ipairs(forest:vote(row)) do s = s + p end
    worst = math.max(worst,math.abs(s - 1)) end
  assert(worst < 1e-9)
  print("vote: on every row, class shares sum to 1") end

eg["--forest"] = function()
  local tb,y,train,test,a = fake(400)
  y = klassof(tb)
  train, test = halves(tb.rows)
  a = aucs(Forest(tb,train,y):votes(test,y))
  assert(a > 95)
  print(fmt("forest: AUC %.1f on held-out rows",a)) end

eg["--predict"] = function()
  local tb,at,y,train,test,got,base = fakereg(400)
  at = tb.cols.y[1].at
  y = function(row) return row[at] end
  train, test = halves(tb.rows)
  got, base = regscore(tb,train,test,y)
  assert(got < base / 4)
  print(fmt("predict: MAE %.1f vs %.1f for the mean",got,base)) end

eg["--distx"] = function()
  local tb,a,c,z = fake(100)
  a, c, z = {1,0,"x"}, {2,0,"x"}, {100,100,"y"}
  assert(distx(tb,a,a) == 0 and distx(tb,a,c) < distx(tb,a,z)
         and distx(tb,a,z) <= 1)
  print(fmt("distx: near %.2f < far %.2f",distx(tb,a,c),distx(tb,a,z)))
  end

eg["--acquire"] = function()
  local rows,tb,y,both,best,rest = {{"A","Y-"}}
  for v = 1, 300 do push(rows,{v, v}) end              -- best: small Y
  tb = Tbl(rows)
  y = function(r) return tb:disty(r) end
  both, best, rest = acquire(tb,tb.rows,y,4,30,true)
  assert(#both.rows == 30 and #best.rows + #rest.rows == 30
         and #best.rows == math.floor(30 ^ the.bexp)
         and mean(map(best.rows,y)) < mean(map(rest.rows,y)))
  print(fmt("acquire: 30 labels; best's %d rows beat rest on average",
            #best.rows)) end

eg["--csv"] = function()
  local f,file,rows = os.tmpname()
  file = io.open(f,"w")
  file:write("A, job\r\n 1, a\n\n?,b \n")
  file:close()
  rows = csv(f)
  os.remove(f)
  assert(#rows == 3 and rows[1][2] == "job" and rows[2][1] == 1
         and rows[3][1] == "?" and rows[3][2] == "b")
  print("csv: trims, skips blanks, numbers become numbers") end

eg["--rand"] = function()
  local a,c
  srand(7); a = {rand(100),rand(100),rand(100)}
  srand(7); c = {rand(100),rand(100),rand(100)}
  assert(a[1] == c[1] and a[2] == c[2] and a[3] == c[3])
  print("rand: one seed, one sequence") end

eg["--shuffle"] = function()
  local t,u,seen
  t, seen = {}, {}
  for j = 1, 50 do t[j] = j end
  u = shuffle(t)
  for _, v in ipairs(u) do seen[v] = true end
  assert(#u == 50 and #seen == 50 and t[1] == 1)
  print("shuffle: a new permutation; the input is untouched") end

eg["--bisect"] = function()
  local t = {10,20,20,30}
  assert(bisect(t,20) == 1 and bisect(t,20,true) == 3
         and bisect(t,5) == 0 and bisect(t,99) == 4)
  print("bisect: values below, or at-or-below, v") end

-- Tests of this file's own scoring and folds -----------------------------
eg["--auc"] = function()
  assert(auc({3,4},{1,2}) == 1 and auc({1,2},{3,4}) == 0
         and auc({1},{1}) == .5)
  print("auc: 1 perfect, 0 reversed, .5 for ties") end

eg["--confusion"] = function()
  local u = confusion{{1,{.9,.1}},{1,{.8,.2}},{1,{.3,.7}},
                      {2,{.2,.8}},{2,{.6,.4}}}
  assert(u[1].n == 3 and math.abs(u[1].pd - 200/3) < 1e-9
         and u[1].pf == 50 and math.abs(u[1].prec - 200/3) < 1e-9
         and u[2].pd == 50 and math.abs(u[2].pf - 100/3) < 1e-9)
  print(fmt("confusion: class 1 pd %.0f pf %.0f prec %.0f",
            u[1].pd,u[1].pf,u[1].prec)) end

eg["--xval"] = function()
  local all,seen,ok = xval(10,5,2,1), {}, true
  for _, ids in ipairs(all) do
    for _, x in ipairs(ids) do seen[x] = (seen[x] or 0) + 1 end end
  for x = 0, 9 do ok = ok and seen[x] == 5 end
  assert(ok and #all == 10 and #all[1] == 5)
  print("xval: 5x2 = 10 folds; each row tested once per repeat") end

eg["--private"] = function()
  local a,c = table.concat(xval(20,1,2,the.seed)[1]," ")
  for _ = 1, 99 do rand() end
  c = table.concat(xval(20,1,2,the.seed)[1]," ")
  assert(a == c and a ~= table.concat(xval(20,1,2,7)[1]," "))
  print("private: learner draws never move the folds") end

eg["--cache"] = function()
  local f,file,got,want,ok = os.tmpname()
  file = io.open(f,"w")
  file:write(table.concat(cachelines(30),"\n"),"\n")
  file:close()
  got, want = cached(f,30), xval(30,the.m,the.n,the.seed)
  ok = pcall(cached,f,31)
  os.remove(f)
  assert(#got == #want and table.concat(got[3]," ")
                        == table.concat(want[3]," ") and not ok)
  print("cache: file and RAM agree; a stale header fails") end

eg["--splits"] = function()
  local raw,n = {{"A"}}
  for v = 1, 20 do raw[#raw + 1] = {v} end
  for _, fold in ipairs(splits(raw)) do
    n = {}
    for _, rows in ipairs(fold) do
      for _, row in ipairs(rows) do n[row] = (n[row] or 0) + 1 end end
    for j = 2, #raw do assert(n[raw[j]] == 1) end end
  print("splits: every row in train or test, never both") end


if arg and arg[0] and arg[0]:match("balsa_eg") then cli(arg) end
return _ENV
