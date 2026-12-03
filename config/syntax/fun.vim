" fun.vim: the .fun dialect -- lua with fun{}, no then/do/end/local.
" (c) 2026 Tim Menzies, MIT license
if exists("b:current_syntax") | finish | endif

syn keyword funKeyword   fun let return if else elseif for while in break
syn keyword funOperator  and or not
syn keyword funConstant  true false nil
syn keyword funBuiltin   table math string io os ipairs pairs print
syn keyword funBuiltin   tostring tonumber type require setmetatable
syn keyword funTodo      TODO FIXME XXX contained

" fun NAME(...)  -- highlight the name
syn match funFunction    "\<fun\>\s\+\zs[A-Za-z_][A-Za-z0-9_.]*"

" ALLCAPS = a class's method table (TBL, NUM, ...); defined after
" funFunction so TBL wins in "fun TBL.labelall"
syn match funClass       "\<[A-Z][A-Z0-9_]\+\>"

syn match funNumber      "\<\d\+\%(\.\d*\)\?\%([eE][+-]\?\d\+\)\?\>"
syn match funNumber      "\<0[xX]\x\+\>"
syn match funNumber      "\<\.\d\+\>"

syn region funString     start=+"+ skip=+\\"+ end=+"+ oneline
syn region funString     start=+'+ skip=+\\'+ end=+'+ oneline
syn region funString     start="\[\[" end="\]\]"

syn match  funComment    "--.*$" contains=funTodo
syn region funComment    start="--\[\[" end="\]\]" contains=funTodo

hi def link funKeyword   Keyword
hi def link funOperator  Operator
hi def link funConstant  Constant
hi def link funBuiltin   Identifier
hi def link funFunction  Function
hi def link funClass     PreProc
hi def link funNumber    Number
hi def link funString    String
hi def link funComment   Comment
hi def link funTodo      Todo

let b:current_syntax = "fun"
