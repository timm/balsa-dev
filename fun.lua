-- vim: set ts=2 sw=2 sts=2 et cc=75:
-- fun.lua: run a .fun program.
--
-- fun is Lua with less ceremony. Four changes, nothing else:
--   fun f(x) { ... }        not function f(x) ... end
--   if x { } else { }       braces, not then/end (for/while too)
--   let a,b = 1,2           not local
--   for v in *t             a list's values  (ipairs)
--   for j,v in *t           ... and their index
--   for k,v in t            a map            (pairs)
-- A { opens a block only when fun/if/elseif/for/while/else is
-- waiting for one; every other { } is a table, as in Lua. Strings,
-- comments and all else are plain Lua. return stays. Line numbers
-- survive translation, so stack traces point at the .fun source.
--
-- To run:        ./FILE.fun a b c    (first line: #!/usr/bin/env fun,
--                                     once: chmod +x, make install-fun)
--                fun FILE.fun a b c
--                luajit fun.lua FILE.fun a b c
-- To make Lua:   fun -c FILE.fun > FILE.lua
--                luajit fun2lua.lua FILE.fun > FILE.lua
-- From Lua:      require "fun2lua"   -- now require finds .fun files
--
-- The transpiler itself lives in fun2lua.lua.
-- (c) 2026 Tim Menzies <timm@ieee.org>, MIT license
package.path = (arg[0]:match("(.*[/\\])") or "") .. "?.lua;" ..
               package.path
local file = assert((...), "usage: luajit fun.lua FILE.fun [args]")
return require("fun2lua").chunk(file)(select(2, ...))
