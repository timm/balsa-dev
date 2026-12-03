#!/bin/sh
# fun: run a .fun program; -c translates it to Lua on stdout.
#   fun xxx.fun a b c      run
#   fun -c xxx.fun         generate lua
here=$(dirname "$(readlink -f "$0" 2>/dev/null || echo "$0")")
if [ "$1" = -c ]; then shift; exec luajit "$here/fun2lua.lua" "$@"; fi
exec luajit "$here/fun.lua" "$@"
