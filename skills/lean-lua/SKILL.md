---
name: lean-lua
description: Review or rewrite Lua in the user's compact Tree style. Use for readability passes, generated Lua cleanup, and comparisons with the hand-edited balsa.lua.
---

# Lean Lua

Use the NUM and YS sections of `balsa.lua` as the style reference. Read
`Num`, `NUM.add`, `NUM.fold`, `Ys`, `YS.add`, and `YS.fold` before
rewriting. A compact function should be easy to follow from top to
bottom. Each line should have a visible job, and a short name should keep
the same meaning throughout the operation.

## Conventions

- Use a private environment with standard-global lookup. Define module
  functions with bare `function name(...)` and finish with `return _ENV`.
  Returning the environment exposes helper functions. Keep function
  scratch state and private module state local.
- Objects. An UPPERCASE table holds a kind's methods; a Capitalized
  function builds one: `function Num(txt,at) return new(NUM,{...}) end`,
  where `function new(mt,t) mt.__index = mt; return setmetatable(t,mt) end`.
  Inherit the same way: `NUM, SYM = new(COL,{}), new(COL,{})`.
- Methods take `i` first, `function NUM.add(i,v)`, and are called with a
  colon, `col:add(v)`. `i` always means this object: never a loop index
  (use `j`, `b`, `k`) and never some other argument.
- One name per idea. `v` is a cell value, `label` its small integer,
  `col` a column, `tb` a `Tbl`. Do not keep an alias for a renamed thing.
- Group by class: COL, NUM, SYM, YS, TBL, TREE, FOREST, then the
  utilities. A helper that only one class calls sits with that class,
  just before the method that uses it.
- Use one local declaration immediately after the function header, as in
  `local u,k` in `shuffle`. Keep assignments where the values become
  meaningful. Let Lua scope its own loop variables. Preserve an inner local
  when shadowing, a fresh binding captured by a closure, or lifetime matters.
  When the declaration mixes several stages, reconsider the function's shape.
- Indent two spaces. Keep the Vim modeline
  `-- vim: set ts=2 sw=2 sts=2 et cc=75:` at the top. Aim for 75 columns.
  Join standalone `end` lines to the preceding line.
- Replace generated accumulator scaffolding with direct loops. Use `out[i]`
  when the loop already supplies the output index, or `out[#out + 1]` to
  append. Share a rule when the reader would otherwise verify it twice.
- In style passes, edit only `balsa.lua` (and its rig, `balsa_eg.lua`).
  Preserve signatures, table fields, row and RNG order, and results.

## Speed

LuaJIT compiles method lookup away, through `__index` tables or
functions, so objects cost nothing. It cannot compile string patterns
(`match`, `gmatch`, `gsub`): keep them off hot paths, and test bytes with
`s:byte(1)` instead. Reuse summaries rather than building one per bin per
column per node (see the pool in `COL.bins`); short-lived tables are what
LuaJIT's collector is slow at. Time with the fastest of several runs: an
occasional run is several times slower for no reason in the code.

## Review

Find the lines that force the reader to reconstruct meaning from elsewhere.
In `Tree`, follow the split from `best_cut` through `col, v` into the node
fields. Look for repeated recursive arguments that obscure what changes.
In `NUM.fold`, trace the sign of `inc`, the possible alias between `u` and
`i`, and the change of reference mean. `YS.fold`'s class-count update is a
good example of compact code whose intent is visible on the line.

After any change, replay recorded folds under both `luajit` and `lua`
(`balsa_eg.lua --replay`, `--regreplay`): the scores must not move.

When asked to measure leanness, count characters on trimmed, nonblank code
lines, skipping full-line comments. Report code lines and lines over 75
columns alongside that count. Counts of explicit local declarations and
standalone ends can show where the reduction came from. Read the changed
functions against the examples above before judging a style pass.
