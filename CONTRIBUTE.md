# Contributing: Lua conventions

balsa is small on purpose. Every rule below serves one of three goals:
**fast** under LuaJIT, **short** enough to read in one sitting, and
**reproducible** to the last digit. `balsa.lua` is the style reference;
when this file and that code disagree, fix one of them.

## Targets

- LuaJIT first; the same code must also run, unchanged, on Lua 5.1-5.4
  (hence `if setfenv then setfenv(1,_ENV) end`).
- Standard library only. No rocks, no C modules, no `require` of
  anything outside this repo.
- Mac, Linux, and Windows via WSL.

## File shape

Top to bottom, every file is:

```lua
-- vim: set ts=2 sw=2 sts=2 et cc=75:
local help = [[
name: one line saying what this file is for
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license

Options:
  -b --nbins=16       labels per numeric column
  -s --seed=1234567891
]]
local _ENV = setmetatable({},{__index = _G or _ENV})
if setfenv then setfenv(1,_ENV) end
...  new, coerce, settings ...
_ENV.help, the = help, settings(help)
...  classes, then utilities ...
return _ENV
```

- **The help string is the config.** `the` is parsed from it: every
  `--key=value` becomes `the.key`, so a default lives in exactly one
  place and `--help` can never go stale. Values pass through `coerce`:
  numbers become numbers, `true`/`false` become booleans, anything else
  stays a string.
- On the command line `-b 8` sets `the.nbins = 8`; the short letters
  are read from the same help lines. Flags come before actions.
- Private environment, standard-global fallback. Module functions are
  bare `function name(...)`; `return _ENV` exports them all. File-level
  state that callers must not touch is `local`.
- Group by exposition, the order a reader meets the ideas: CONFIG,
  DATA, LABELS, HOT PATH (every measured speed trick, together, with
  its receipts), GROW, SUMMARIES, ACQUIRE, then the utilities. A
  helper sits just before its first use in that story. Each section
  opens with a banner to column 75:

  ```lua
  -- LABELS ------------------------------------------------------------
  -- One or two lines: this chapter's idea.
  ```

## Objects

- An UPPERCASE table holds a kind's methods; a Capitalized function
  builds one:

  ```lua
  function new(mt,t)  mt.__index = mt; return setmetatable(t,mt) end
  function Num(txt,at)  return new(NUM,{at=at, txt=txt, n=0, mu=0}) end
  ```

- **No inheritance, with one exception:** `Num` and `Sym` share
  `COL`'s methods (`bins`, `cuts`, `goes_left`, `split`):
  `NUM, SYM = new(COL,{}), new(COL,{})`. One level, a table of shared
  methods, no chains, no overriding a parent method. Anything deeper,
  write a plain function instead.
- Methods take `i` first and are called with a colon:
  `function NUM.add(i,v) ... end`, then `col:add(v)`.
- `i` always means *this object*: never a loop index, never another
  argument.

## Names are the type hints

Lua has no types, so a parameter's name says what it holds. Read a
signature and you know what to pass:
`function COL.cuts(i,rows,targets,mk,bins,leaf)`.

| name          | holds                                    |
|---------------|------------------------------------------|
| `i`           | self, always; nothing else, ever         |
| `num`         | a `Num`                                  |
| `sym`         | a `Sym`                                  |
| `ys`          | a target summary (Num, or a Sym of class counts) |
| `mk`          | a function that makes an empty summary   |
| `targets`     | each row's y value, in row order         |
| `col`         | either one (`Num` or `Sym`)              |
| `tb`          | a `Tbl`                                  |
| `row`, `rows` | one csv row, a list of them              |
| `v`           | a cell value                             |
| `label`       | a value's small integer bin              |
| `s`           | a string                                 |
| `n`           | a count or other number                  |
| `t`, `u`      | a table in, a table being built out      |
| `fn`          | a function                               |
| `j`, `k`      | loop indexes                             |

Plurals are lists of the singular (`rows`, `cols`, `vs`). One name per
idea, used the same way everywhere. Do not keep an alias for
something renamed.

## Functions

- **No spaces in a parameter list, except two before the
  optionals.** `function SYM.add(i,v,  inc)`: callers pass `i,v`;
  `inc` is optional and defaults inside. `function Col(  txt,at)`:
  all optional. Never `function f(a, b)`. So the gap in a signature
  is the one place a reader sees where required ends.
- One `local` line right after the header for the remaining
  scratch, as in `local u,k` in `shuffle`. Assign where the value means
  something. Let loops scope their own variables.
- One-liners keep two spaces between header and body:
  `function NUM.mid(i)  return i.mu end`.
- Join closing `end`s onto the last line: `... end end end`.
- Two-space indent, 75 columns.
- Replace accumulator scaffolding with direct loops: `u[j] = ...` when
  the loop gives the index, `u[#u+1] = ...` to append.

## Comments

Say *why*, or what a reader cannot see from the line. One line above a
tricky step beats a paragraph above the function. No comment that
repeats the code.

## Data

- Csv header names: uppercase first letter = number, else symbol.
  Last char: `+` maximize, `-` minimize, `!` class, `X` skip.
- `"?"` is unknown, in every column, everywhere.
- Rows keep file order in the list `csv()` returns; fold ids index
  that list (0-based, header excluded). Never reorder it in place.

## Randomness

- Park-Miller only (`srand`, `rand`), never `math.random`: one seed
  gives one answer on every interpreter.
- Train/test splits use their **own** generator instance, so how many
  numbers a learner draws can never change which rows it is tested on.

## Speed

LuaJIT compiles method lookup away, so objects are free. It does not
compile string patterns (`match`, `gmatch`, `gsub`): keep them off hot
paths and test bytes with `s:byte(1)`. Short-lived tables are what its
collector is slow at, so reuse summaries (see `bins` in `COL.bins`:
each `Forest` makes one table of them, handed down to every tree).
Read and bin a data set once, then loop folds in RAM. Time with the
fastest of several runs.

## Tests

- Tests live in the `_eg.lua` file as `eg["--name"]`, registered in
  **the order the code is explained**, and `--all` runs them in that
  order.
- Each test: reset the seed, one `assert`, one short `print` saying
  what was checked. Tests restore any `the` setting they change.
- `--all` exits non-zero on any failure, so `make test` works.
- A style change must not move a single score: replay recorded folds
  under both `luajit` and `lua` before and after.
