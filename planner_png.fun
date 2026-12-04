-- vim: set ts=2 sw=2 sts=2 et cc=75:
-- planner_png.fun: planner.fun on every optimize set. Prints the
-- numbers, then draws them (gnuplot) into planner.pdf.
-- usage: fun planner_png.fun [-E 20 -K 4 ...] [set ...]
--   no sets: every line of runs/active-sets.txt; MOOTOPT= data dir.
-- (c) 2026 Tim Menzies <timm@ieee.org>, MIT license
let P = require "planner"
let _ENV = setmetatable({},{__index = P})
if setfenv { setfenv(1,_ENV) }

let fmt, floor = string.format, math.floor
let RIVALS, METHODS = {"rand","copy"}, {"conf","plan","tree"}
let SCORE_KEYS = {"conf","plan"}
let say = fun(...) { print(fmt(...)) }

-- STATS -----------------------------------------------------------------
fun mean(t) {
  let s = 0
  for v in *t { s = s + v }
  return s / math.max(1,#t) }

fun median(t) {
  let u = sort(map(t,fun(v) { return v }))
  return #u == 0 and 0 or u[floor((#u + 1) / 2)] }

fun ranks(xs) {                       -- ties share their mean rank
  let ix,r,j,k = {}, {}, 1
  for i = 1, #xs { ix[i] = i }
  sort(ix,fun(a,b) { return xs[a] < xs[b] })
  while j <= #ix {
    k = j
    while k < #ix and xs[ix[k + 1]] == xs[ix[j]] { k = k + 1 }
    for m = j, k { r[ix[m]] = (j + k) / 2 }
    j = k + 1 }
  return r }

fun spearman(a,b) {
  let ra,rb,ma,mb,sab,saa,sbb = ranks(a), ranks(b)
  ma, mb, sab, saa, sbb = mean(ra), mean(rb), 0, 0, 0
  for i = 1, #ra {
    sab = sab + (ra[i] - ma) * (rb[i] - mb)
    saa = saa + (ra[i] - ma) ^ 2
    sbb = sbb + (rb[i] - mb) ^ 2 }
  return sab / ((saa * sbb) ^ .5 + 1e-32) }

fun jaccard(a,b) {
  let has,both = {}, 0
  for x in *a { has[x] = true }
  for x in *b { if has[x] { both = both + 1 }}
  return both / math.max(1,#a + #b - both) }

fun stability(lists) {                -- mean pairwise jaccard
  let u = {}
  for i = 1, #lists {
    for j = i + 1, #lists { push(u,jaccard(lists[i],lists[j])) }}
  return mean(u) }

-- RUN -------------------------------------------------------------------
let sets = cli({...})
if #sets == 0 {
  for line in io.lines("runs/active-sets.txt") { push(sets,line) }}
let dir = os.getenv("MOOTOPT") or "~/gits/moot/optimize"
if the.list > 0 {
  for set in *sets {
    say("\n# %s: top %d ranges by b/(b+r)",set,the.list)
    say("%6s %6s %5s %5s  %s","conf","plan","b","r","range")
    for j, rg in *ranked_ranges(dir .. "/" .. set .. ".csv","conf") {
      if j <= the.list {
        say("%6.2f %6.2f %5d %5d  %s",rg.conf,rg.plan,rg.best,rg.rest,
            show(rg)) }}}
  os.exit(0) }
let runs,K = {}, the.kmax
for j, s in *sets {
  let t0 = os.clock()
  push(runs,study(dir .. "/" .. s .. ".csv"))
  io.stderr:write(fmt("%2d/%d %6.1fs %s\n",j,#sets,os.clock() - t0,s)) }

-- Mean over sets of each set's median delta; null and ceil are flat.
fun curve(arm,k) {
  k = (arm == "null" or arm == "ceil") and 0 or k
  return mean(map(runs,fun(r) { return median(r.delta[arm][k]) })) }

fun se(arm,k) {                       -- sd/sqrt(n) of those medians
  let ms,mu,ss
  k = (arm == "null" or arm == "ceil") and 0 or k
  ms = map(runs,fun(r) { return median(r.delta[arm][k]) })
  mu, ss = mean(ms), 0
  for m in *ms { ss = ss + (m - mu) ^ 2 }
  return (ss / math.max(1,#ms - 1)) ^ .5 / (#ms) ^ .5 }

fun wins(a,b,k) {                     -- sets where a's median beats b's
  let n = 0
  for r in *runs {
    if median(r.delta[a][k]) > median(r.delta[b][k]) { n = n + 1 }}
  return n }

-- Pooled (gain, delta) pairs, cut into 4 equal groups by gain.
fun quartiles(key) {
  let pts,u,lo,hi = {}, {}
  for r in *runs { for p in *r.dose { push(pts,p) }}
  pts = keysort(pts,fun(p) { return p[key] })
  for q = 1, 4 {
    lo, hi = floor((q - 1) * #pts / 4) + 1, floor(q * #pts / 4)
    let ds = {}
    for j = lo, hi { push(ds,pts[j][3]) }
    u[q] = median(ds) }
  return u }

fun rho(key) {                        -- median over sets
  return median(map(runs,fun(r) {
    return spearman(map(r.dose,fun(p) { return p[key] }),
                    map(r.dose,fun(p) { return p[3] })) })) }

-- PRINT -----------------------------------------------------------------
say("# %d sets, 5x2 folds, %d labels, %d rows planned per fold",
    #runs, the.budget, the.eval)
say("# delta = old d2h - new d2h (+ = better); mean of per-set medians")
let head = "arm  "
for k = 1, K { head = head .. fmt("   k=%d",k) }
say("%s   best@80%%  delta/attr",head)
for arm in *ARMS {
  let line,top,k80 = fmt("%-5s",arm), -math.huge
  for k = 1, K { top = math.max(top,curve(arm,k))
                 line = line .. fmt(" %6.3f",curve(arm,k)) }
  for k = K, 1, -1 { if curve(arm,k) >= .8 * top { k80 = k }}
  if arm ~= "null" and arm ~= "ceil" {
    line = line .. fmt("   k=%d      %6.3f",k80,curve(arm,k80) / k80) }
  say("%s",line) }
say("# standard error (sd/sqrt(%d) of the per-set medians)",#runs)
for arm in *ARMS {
  let line = fmt("%-5s",arm)
  for k = 1, K { line = line .. fmt(" %6.3f",se(arm,k)) }
  say("%s",line) }
for vs in *RIVALS {
  let line = fmt("plan beats %-4s on (of %d sets):",vs,#runs)
  for k = 1, K { line = line .. fmt(" k%d=%d",k,wins("plan",vs,k)) }
  say("%s",line) }
let qc,qp = quartiles(1), quartiles(2)
say("dose: median delta per gain quartile, low to high")
say("  conf %s  rho=%.2f",table.concat(map(qc,fun(v) {
    return fmt("%.3f",v) })," "),rho(1))
say("  plan %s  rho=%.2f",table.concat(map(qp,fun(v) {
    return fmt("%.3f",v) })," "),rho(2))
let stab = {}
for m in *METHODS {
  stab[m] = mean(map(runs,fun(r) { return stability(r.tops[m]) }))
  say("stability %-4s %.2f  (top-%d columns, jaccard over folds)",
      m,stab[m],the.top) }

-- DRAW ------------------------------------------------------------------
-- Colors follow the arm, in a fixed order; null and ceil are greys.
let COLOR = {rand="#257de0", conf="#f47230", plan="#00b894",
             copy="#f2a600", tree="#ee7fac"}
let tmp = os.tmpname()
let f = io.open(tmp .. ".a","w")
for k = 1, K {
  f:write(k)
  for arm in *ARMS { f:write(" ",curve(arm,k)) }
  f:write("\n") }
f:close()
f = io.open(tmp .. ".b","w")
for q = 1, 4 { f:write(q," ",qc[q]," ",qp[q],"\n") }
f:close()
f = io.open(tmp .. ".c","w")
for j, m in *METHODS {
  f:write(j," ",stab[m]," ",tonumber(COLOR[m]:sub(2),16)," ",m,"\n") }
f:close()

let lines = {}
for j, arm in *ARMS {
  if COLOR[arm] {
    push(lines,fmt([['%s.a' u 1:%d w lp lw 2 pt 7 ps .5 ]] ..
                   [[lc rgb '%s' t '%s']],tmp,j + 1,COLOR[arm],arm)) }}
push(lines,fmt([['%s.a' u 1:2 w l lw 1.5 dt 2 lc rgb '#999999' t 'null']],
               tmp))
push(lines,fmt([['%s.a' u 1:8 w l lw 1.5 dt 3 lc rgb '#555555' t 'ceil']],
               tmp))
f = io.open(tmp .. ".gp","w")
f:write(fmt([[
set terminal pdfcairo size 11in,3.6in font "Helvetica,10"
set output "planner.pdf"
set multiplot layout 1,3 title "Planning on %d optimize sets: \
rand:1nn, %d labels, 5x2 folds"
set grid ytics lc rgb '#dddddd'
set border 3; set tics nomirror
set title "Effect: d2h gained vs attributes changed"
set xlabel "k = attributes changed"
set ylabel "Δd2h (old - new; + is better)"
set xtics 1; set key at graph .99, graph .9 right top font ",9"
plot %s
set title "Dose: does a bigger score gain buy more?"
set xlabel "score gain, quartile (1 = least)"
set ylabel "median Δd2h"
plot '%s.b' u 1:2 w lp lw 2 pt 7 ps .5 lc rgb '%s' \
       t sprintf('conf, ρ=%.2f'), \
     '%s.b' u 1:3 w lp lw 2 pt 7 ps .5 lc rgb '%s' \
       t sprintf('plan, ρ=%.2f')
set title "Stability: same top-%d columns, fold to fold?"
set xlabel ""; set ylabel "mean pairwise Jaccard (1 = same)"
set yrange [0:1]; set xrange [0.4:3.6]; set boxwidth 0.6
set style fill solid 1.0 noborder
plot '%s.c' u 1:2:3:xtic(4) w boxes lc rgb variable notitle
unset multiplot
]],#runs,the.budget,table.concat(lines,", \\\n     "),
   tmp,COLOR.conf,rho(1),tmp,COLOR.plan,rho(2),the.top,tmp))
f:close()
os.execute("gnuplot " .. tmp .. ".gp")
-- the same plot again, as a png: swap the first two lines
let gp = io.open(tmp .. ".gp"):read("*a")
gp = gp:gsub("pdfcairo size 11in,3.6in","pngcairo size 1650,540",1)
f = io.open(tmp .. ".gp","w")
f:write((gp:gsub("planner%.pdf","planner.png",1)))
f:close()
os.execute("gnuplot " .. tmp .. ".gp")
say("# wrote planner.pdf, planner.png")

-- HEAT ------------------------------------------------------------------
-- Two maps, one color scale. x = k; y = mean gain per changed
-- attribute (bins of .2) of conf = b/(b+r) (left) or plan =
-- b^2/(b+r) (right); color = median delta of the pooled swaps there
-- (n >= 20, else blank).
let n,top = 0, 0
for r in *runs { n = n + #r.heat }

fun heat(j,file) {                    -- j: where the gain sits in p
  let cells,b,ds,z = {}
  for r in *runs {
    for p in *r.heat {
      b = math.min(9,floor((p[j] + 1) / .2))
      cells[p[1]] = cells[p[1]] or {}
      cells[p[1]][b] = cells[p[1]][b] or {}
      push(cells[p[1]][b],p[3]) }}
  f = io.open(file,"w")
  for k = 1, K {
    for b = 0, 9 {
      ds = cells[k] and cells[k][b] or {}
      z = #ds >= 20 and median(ds) or nil
      if z { top = math.max(top,math.abs(z)) }
      f:write(k," ",-.9 + .2 * b," ",z or "NaN"," ",#ds,"\n") }
    f:write("\n") }
  f:close() }

heat(2,tmp .. ".h2")
heat(4,tmp .. ".h4")
let panel = [[
set title "%s"
set ylabel "mean %s gain per changed attribute"
plot '%s' u 1:2:3 w image notitle, \
     '' u 1:2:($4 >= 20 ? sprintf("%%.2f\nn=%%d",$3,$4) : "") \
        w labels font ",8" notitle
]]
f = io.open(tmp .. ".gh","w")
f:write(fmt([[
set terminal pngcairo size %d,700 font "Helvetica,11"
set output "planner_heat.png"
set multiplot layout 1,2 title "Random swaps: %d, over %d sets \
(median Δd2h per cell; one color scale)"
set xlabel "k = attributes changed"
set xrange [0.5:%d.5]; set yrange [-1:1]; set xtics 1; set ytics .2
set cbrange [-%.3f:%.3f]; set cblabel "Δd2h (+ = better)"
set palette defined (-1 "#c0392b", 0 "#eeeeee", 1 "#1a9850")
set border 3; set tics nomirror
]],2 * (250 + 90 * K),n,#runs,K,top,top))
f:write(fmt(panel,"conf = b/(b+r)","b/(b+r)",tmp .. ".h2"))
f:write(fmt(panel,"plan = b²/(b+r)","b²/(b+r)",tmp .. ".h4"))
f:write("unset multiplot\n")
f:close()
os.execute("gnuplot " .. tmp .. ".gh")
say("# wrote planner_heat.png (%d swaps)",n)
-- Which score ranks swaps better? Spearman of gain vs delta, per set.
for key in *SCORE_KEYS {
  let j = key == "conf" and 2 or 4
  say("swaps: rho(%s gain, delta) median over sets = %.3f",key,
      median(map(runs,fun(r) {
        return spearman(map(r.heat,fun(p) { return p[j] }),
                        map(r.heat,fun(p) { return p[3] })) }))) }
