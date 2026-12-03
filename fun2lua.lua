-- vim: set ts=2 sw=2 sts=2 et cc=75:
-- fun2lua.lua: the .fun dialect's transpiler (fun{}, let,
-- for v in *t; see balsa.fun's header). fun.lua runs .fun programs.
-- To translate: luajit fun2lua.lua FILE.fun > FILE.lua
-- As a library: require "fun2lua" teaches require to load .fun
-- files (tried after the normal loaders) and returns
-- {transpile=..., chunk=...}.
-- Words are a table lookup. Braces are not: a { opens a block when
-- an opener (OPENS, below) is still waiting for one, and every
-- other { is a table, so } is "end" or "}" by what it closes.
-- (c) 2026 Tim Menzies <timm@ieee.org>, MIT license
local SWAP  = {fun = "function", let = "local"}
local OPENS = {fun = "", ["else"] = "", ["if"] = "then",  -- a block
               ["elseif"] = "then", ["for"] = "do", ["while"] = "do"}

local function transpile(src)
  src = src:gsub("^#", "--#")              -- a shebang is a comment
  local out, j, n, stack, pend = {}, 1, #src, {}
  local function emit(s)  out[#out+1] = s end
  local function copy(pat,  s) s= src:match(pat,j); emit(s); j=j + #s end
  local function forhead(  h,v,e)  -- a generic-for, up to its "{"
    h = src:match("^[^{]*", j); j = j + #h
    v, e = h:match("^(.-) in (.-)%s*$")
    if not v then return emit(h) end                  -- numeric for
    if e:find("^%*") then                             -- list values
      v, e = v:find(",") and v or " _,"..v, "ipairs("..e:sub(2)..")"
    elseif not e:find("%(") then e = "pairs("..e..")" end  -- a map
    emit(v.." in "..e.." ") 
  end
  while j <= n do
    local c = src:sub(j,j)
    if c == "-" and src:sub(j,j+1) == "--" then copy("^%-%-[^\n]*")
    elseif c == "[" and src:sub(j,j+1) == "[[" then copy("^%[%[.-%]%]")
    elseif c == '"' or c == "'" then copy("^"..c.."[^"..c.."]*"..c)
    elseif c:match("[%a_]") then
      local w = src:match("^[%a_][%w_]*", j)
      j = j + #w
      emit(SWAP[w] or w)
      pend = OPENS[w] or pend
      if w == "for" then forhead() end
    elseif c == "{" then
      j = j + 1
      if pend then emit(pend); pend = nil; stack[#stack+1] = "blk"
      else emit("{"); stack[#stack+1] = "tbl" end
    elseif c == "}" then
      j = j + 1
      local nxt = src:match("^%s*(%a+)", j)
      if stack[#stack] == "tbl" then stack[#stack] = nil; emit("}")
      elseif nxt ~= "else" and nxt ~= "elseif" then  -- else: carry on
        stack[#stack] = nil                          -- }} is fine
        emit(src:sub(j,j) == "}" and "end " or "end") end
    else emit(c); j = j + 1 end end
  return table.concat(out) end

local function chunk(file)
  return assert((loadstring or load)(
    transpile(assert(io.open(file)):read("*a")), "@" .. file)) end

local name = ...
if name and name:match("%.fun$") then               -- translate one
  io.write(transpile(assert(io.open(name)):read("*a")))
else                                                -- a library
  table.insert(package.searchers or package.loaders, function(mod)
    local path = package.searchpath and
      package.searchpath(mod, package.path:gsub("%.lua", ".fun"))
    if not path then return "\n\tno file '" .. mod .. ".fun'" end
    return chunk(path) end)
  return {transpile = transpile, chunk = chunk} end
