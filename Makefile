# balsa-dev: the mess. Rigs, results, the lisp twin, charts.
# The learner is balsa.lua (tree.py is its Python twin). The
# shippable rock will be ../balsa.
# Long payloads live at the end as comment blocks #<name> ... ;
# make greps its own source to build them (see mark). Inside a
# block, {Tmp} and {Here} are filled in by sed at extraction time.
SHELL := bash
.SILENT:

Tmp  ?= $(HOME)/tmp/balsa-dev
Here := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))

help: ## show this help
	grep -hE '^[a-z.%/-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*## /\t/'

msg ?= saving

push: ## git add this dir, commit (msg="..."), push
	git add . && { git commit -m "$(msg)" || true; } && git push

genrun: ## old way: 5x2 classification over 39 sets (pypy3) -> a dat
	pypy3 gen.py

#-- harness: every learner, the same folds, sets in parallel -------
# make cache   one fold-ids file per set   -> cache/<Task>/<set>.ids
# make run     Learners= on every set, J jobs -> out/<learner>/<Task>/<set>.txt
# Task=classify|regression|optimize; Sets="classify/diabetes ..." to
# pick a few. Every out/ line: learner task set rep fold metric value
# secs.
Moot  ?= $(HOME)/gits/moot
Task  ?= classify
LUA   ?= luajit
J     ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
Folds ?= -m 5 -n 2 -s 1234567891
Csvs  := $(wildcard $(Moot)/$(Task)/*.csv $(Moot)/$(Task)/*/*.csv)
Sets  ?= $(Csvs:$(Moot)/%.csv=%)

.DELETE_ON_ERROR:
.PHONY: test demo cache run funtest vim FORCE

test: ## balsa's tests, under luajit and lua
	luajit balsa_eg.lua --all && lua balsa_eg.lua --all

Funtmp := /tmp/balsa-funtest

funtest: ## transpile balsa.fun to lua, then run the full test rig on it
	mkdir -p $(Funtmp)
	luajit fun2lua.lua balsa.fun > $(Funtmp)/balsa.lua
	cd $(Funtmp) && luajit $(PWD)/balsa_eg.lua --all \
	             && lua    $(PWD)/balsa_eg.lua --all

Bin ?= /opt/homebrew/bin

install: vim install-fun ## new machine: everything, one command

install-fun: ## link the fun runner onto the PATH (Bin=)
	ln -sf $(PWD)/fun $(Bin)/fun
	echo 'now "#!/usr/bin/env fun" scripts run anywhere'

# config/ is generated from this Makefile's comment blocks (see mark)
config/syntax/fun.vim: $(Here)/Makefile
	mkdir -p config/syntax
	$(call mark,fun.vim) > $@

config/fun-ftdetect.vim: $(Here)/Makefile
	mkdir -p config
	$(call mark,fun-ftdetect.vim) > $@

vim: config/syntax/fun.vim config/fun-ftdetect.vim ## install .fun syntax + filetype into nvim and vim
	mkdir -p ~/.config/nvim/syntax ~/.config/nvim/ftdetect \
	         ~/.vim/syntax ~/.vim/ftdetect
	cp config/syntax/fun.vim ~/.config/nvim/syntax/fun.vim
	cp config/syntax/fun.vim ~/.vim/syntax/fun.vim
	cp config/fun-ftdetect.vim ~/.config/nvim/ftdetect/fun.vim
	cp config/fun-ftdetect.vim ~/.vim/ftdetect/fun.vim

Demo ?= $(Moot)/classify/diabetes.csv

demo: ## balsa (1 tree, 30 trees) on 5x2 folds of Demo=file.csv, mean auc
	$(LUA) balsa_eg.lua -d $(Demo) --run | awk '\
	  {n[$$1]++; v[$$1]+=$$7; s[$$1]+=$$8; m=$$6} \
	  END {for (k in n) printf "%-8s %s %6.2f  %.3fs/fold  (%d folds)\n", \
	         k, m, v[k]/n[k], s[k]/n[k], n[k]}' | sort

cache: $(Sets:%=cache/%.ids) ## fold ids for every set in Task

Learners ?= balsa

run: ## Learners= (balsa lgbm tabicl) on every set in Task, J at a time
	$(MAKE) -k -j$(J) $(foreach l,$(Learners),$(Sets:%=out/$(l)/%.txt))

# cache/.folds holds the fold settings, rewritten only when they
# change, so a new Folds= remakes every cache file (and then every
# result). An ids file is likewise rewritten only when its ids change,
# so editing balsa_eg.lua does not make every cache file look new.
cache/.folds: FORCE
	mkdir -p cache
	echo '$(Folds)' | cmp -s - $@ || echo '$(Folds)' > $@

cache/%.ids: $(Moot)/%.csv balsa_eg.lua cache/.folds
	mkdir -p $(@D)
	$(LUA) balsa_eg.lua $(Folds) -d $< --makecache > $@.tmp
	cmp -s $@.tmp $@ && rm $@.tmp || mv $@.tmp $@

out/balsa/%.txt: $(Moot)/%.csv cache/%.ids balsa.lua balsa_eg.lua
	mkdir -p $(@D)
	$(LUA) balsa_eg.lua $(Folds) -d $< -c cache/$*.ids --run > $@

include rivals/rivals.mk

Rock ?= $(HOME)/gh/balsa

docs: ## render balsa.fun + balsa.lua + balsa_eg.lua into docs/balsa.html
	mkdir -p docs
	python3 hi.py auto balsa.fun balsa.lua balsa_eg.lua > docs/balsa.html

fundocs: ## render balsa.fun (and its tooling) into docs/fun.html
	mkdir -p docs
	python3 hi.py auto balsa.fun fun2lua.lua fun.lua > docs/fun.html

look: docs ## render the docs, then open them in the browser
	open docs/balsa.html 2>/dev/null || xdg-open docs/balsa.html

package: docs ## copy the shipped Lua + docs into the rock repo (Rock=)
	cp balsa.lua balsa_eg.lua CONTRIBUTE.md $(Rock)/
	mkdir -p $(Rock)/docs && cp docs/balsa.html $(Rock)/docs/index.html
	cd $(Rock) && for f in balsa.lua balsa_eg.lua; do \
	  echo "$$f  $$(shasum -a1 $$f | cut -c1-12)  $$(wc -l < $$f) lines"; \
	  done && git status --short
	echo "now: cd $(Rock) && make test && git commit -am ... && git push"

# The paper's checkout; its name differs per machine. Set it in the
# environment (export Paper=...) or on the line (make reg Paper=...).
Paper ?= $(HOME)/gh/jssclose
export Paper
Reg   := MOOTREG=$(HOME)/gits/moot

allfigs: ## the two overview figures: whole corpus, one axis, no groups
	python3 -B allplot.py cls $(Paper)/ens-all-cls.png \
	  runs/nose39-yue.txt runs/se61-yue.txt \
	  runs/nose39-fmap.txt runs/se61-fmap.txt
	python3 -B allplot.py reg $(Paper)/ens-all-reg.png \
	  runs/reg56.csv runs/sereg.csv \
	  runs/reg56-fmap.csv runs/sereg-fmap.csv

Active := runs/active-lua.txt runs/active-secs-heavy.txt

actfig: ## the optimizer figure, in the same layout as Figs 2 and 3
	python3 -B allplot.py act $(Paper)/ens-active.png $(Active) \
	  runs/active-secs-tree.txt

pricetex: ## the price-per-point table
	python3 -B price.py > $(Paper)/price.tex
	echo "wrote $(Paper)/price.tex"

sesoitex: ## the SESOI sweep table: what survives a rising floor
	python3 -B sesoi.py > $(Paper)/sesoi.tex
	echo "wrote $(Paper)/sesoi.tex"

actdelta: ## the closing figure: acq:1nn minus rand:1nn, grey where the test sees no gap
	python3 -B deltaplot.py $(Paper)/ens-active-delta.png a.knn r.knn \
	  runs/active-lua.txt

acttex: ## the optimizer study's variance table, for the back of the paper
	python3 -B actvar.py runs/active-lua.txt \
	  runs/active-secs-heavy.txt > $(Paper)/actvar.tex
	echo "wrote $(Paper)/actvar.tex"

ablfig: ## the acquisition ablation: smart acquire vs random select
	python3 -B allplot.py abl $(Paper)/ens-active-abl.png $(Active)

regfigs: ## redraw the two regression figures into the paper
	$(Reg)/regression python3 -B regplot2.py runs/reg56.csv \
	  $(Paper)/ens-tree-reg-noxse.png
	$(Reg)/optimize   python3 -B regplot2.py runs/sereg.csv \
	  $(Paper)/ens-tree-reg-se.png

regtex: ## regenerate the paper's regression section from runs/
	python3 -B regsection.py runs/reg56.csv runs/sereg.csv \
	  $(Paper)/regfigs.tex > $(Paper)/regression.tex
	echo "wrote $(Paper)/regression.tex and regfigs.tex"

clstex: ## regenerate the paper's classification variance table
	python3 -B clsvar.py runs/nose39-yue.txt runs/se61-yue.txt \
	  > $(Paper)/clsvar.tex
	echo "wrote $(Paper)/clsvar.tex"

fig1: ## the LOC wrapfig + the line-count macros (the old 4-panel fig1 dissolved into Fig 2's COST squares)
	python3 -B fig1.py $(Paper)/loccounts.tex $(Paper)/fig1a.tex > /dev/null
	echo "wrote $(Paper)/fig1a.tex and loccounts.tex"

reg: regfigs allfigs actfig ablfig actdelta regtex pricetex fig1 ## every generated number in the paper, recomputed

sh: $(Tmp)/bashrc $(Tmp)/nvim.lua config/syntax/fun.vim ## bash with our prompt; vi = clean nvim
	bash --rcfile $(Tmp)/bashrc -i

$(Tmp):
	mkdir -p $(Tmp)/undo $(Tmp)/swap $(Tmp)/backup

#-- config files: comment blocks below, extracted by mark ----------
H    := \#
mark  = gawk -v RS= 'index($$0,"$(H)<$(1)>")==1' $(Here)/Makefile | tail -n +2 \
        | sed -e 's/^$(H) \{0,1\}//' -e 's|{Tmp}|$(Tmp)|g' -e 's|{Here}|$(Here)|g'

$(Tmp)/nvim.lua: $(Here)/Makefile | $(Tmp) ; $(call mark,nvim.lua) > $@
$(Tmp)/bashrc:   $(Here)/Makefile | $(Tmp) ; $(call mark,bashrc)   > $@

# ──────────────────────────────────────────────────────────────

#<nvim.lua>
# -- generated by Makefile; edit there, not here
# vim.opt.expandtab   = true
# vim.opt.shiftwidth  = 2
# vim.opt.tabstop     = 2
# vim.opt.number      = true
# vim.opt.wrap        = false
# vim.opt.ignorecase  = true
# vim.opt.smartcase   = true
# vim.opt.colorcolumn = "75"
# vim.opt.clipboard   = "unnamedplus"  -- yank <-> system clipboard
# vim.opt.hlsearch    = true
# vim.opt.undofile    = true
# vim.opt.undodir     = "{Tmp}/undo"
# vim.opt.directory   = "{Tmp}/swap"
# vim.opt.backupdir   = "{Tmp}/backup"
# vim.opt.statusline  = "%f %m %r %=%l:%c"
# vim.filetype.add { extension = { yue = "lua", fun = "fun" } }
# vim.opt.runtimepath:append("{Here}/config")  -- syntax/fun.vim
# vim.cmd [[autocmd BufReadPost * silent! normal! g`"]]
# vim.cmd [[syntax on]]
# vim.cmd [[colorscheme lunaperche]]

# ──────────────────────────────────────────────────────────────

#<bashrc>
# # generated by Makefile; edit there, not here
# export HISTFILE={Tmp}/bash_history
# export HISTCONTROL=ignoredups
# export EDITOR="nvim --clean -u {Tmp}/nvim.lua -i {Tmp}/shada"
# alias vi='$EDITOR'
# alias ls="ls -G"
# alias gs="git status -sb"
# alias gl="git log --oneline --graph -12"
# alias ..="cd .."
# # every ## make rule is a command here (sh excluded: shadows /bin/sh)
# for t in $(gawk -F: '/^[a-z]+:.*##/ && !/^sh:/ {print $1}' {Here}/Makefile); do
#   alias $t="make -C {Here} $t"
# done
# shopt -s autocd 2>/dev/null              # bare dir name = cd
# # prompt: parent/dir (branch*) -- star = dirty working tree
# _p() {
#   local b=$(git branch --show-current 2>/dev/null) s=
#   if [ -n "$b" ]; then
#     [ -n "$(git status --porcelain 2>/dev/null)" ] && s="*"
#     b=" \033[33m($b$s)"
#   fi
#   PS1="\033[36m$(basename "${PWD%/*}")/\W$b\033[0m> "
# }
# PROMPT_COMMAND=_p
# # micros: micro with our keys/look; config in a throwaway dir
# micros() {
#   local tmpdir rc
#   tmpdir=$(mktemp -d)
#   cat << 'EOF' > "$tmpdir/bindings.json"
# {
#     "Alt-/": "lua:comment.comment",
#     "CtrlUnderscore": "lua:comment.comment",
#     "Alt-g": "ToggleHelp",
#     "Alt-|": "VSplit",
#     "Alt-_": "HSplit"
# }
# EOF
#   micro -config-dir "$tmpdir" -colorscheme atom-dark -keymenu true \
#         -tabsize 2 -tabstospaces true "$@"
#   rc=$?
#   rm -rf "$tmpdir"
#   return $rc
# }
# cd {Here}

SE   = binary_config,config,hpo,process,systems
NOSE = behavior_data,financial_data,health_data,misc,rl,sales_data,test
PY   = $(HOME)/.venvs/tabicl/bin/python

optfigs: ## redraw the three optimization figures from runs/opt.csv
	MOOTOPT=$(HOME)/gits/moot/optimize $(PY) -B optplot.py \
	  runs/opt.csv ens-tree-opt.png
	MOOTOPT=$(HOME)/gits/moot/optimize FOLDERS=$(SE) $(PY) -B optplot.py \
	  runs/opt.csv ens-tree-opt-se.png
	MOOTOPT=$(HOME)/gits/moot/optimize FOLDERS=$(NOSE) \
	  TITLE="24 non-SE sets" $(PY) -B optplot.py \
	  runs/opt.csv ens-tree-opt-noxse.png

#<fun.vim>
# " fun.vim: the .fun dialect -- lua with fun{}, no then/do/end/local.
# " (c) 2026 Tim Menzies, MIT license
# if exists("b:current_syntax") | finish | endif
#
# syn keyword funKeyword   fun let return if else elseif for while in break
# syn keyword funOperator  and or not
# syn keyword funConstant  true false nil
# syn keyword funBuiltin   table math string io os ipairs pairs print
# syn keyword funBuiltin   tostring tonumber type require setmetatable
# syn keyword funTodo      TODO FIXME XXX contained
#
# " fun NAME(...)  -- highlight the name
# syn match funFunction    "\<fun\>\s\+\zs[A-Za-z_][A-Za-z0-9_.]*"
#
# " ALLCAPS = a class's method table (TBL, NUM, ...); defined after
# " funFunction so TBL wins in "fun TBL.labelall"
# syn match funClass       "\<[A-Z][A-Z0-9_]\+\>"
#
# syn match funNumber      "\<\d\+\%(\.\d*\)\?\%([eE][+-]\?\d\+\)\?\>"
# syn match funNumber      "\<0[xX]\x\+\>"
# syn match funNumber      "\<\.\d\+\>"
#
# syn region funString     start=+"+ skip=+\\"+ end=+"+ oneline
# syn region funString     start=+'+ skip=+\\'+ end=+'+ oneline
# syn region funString     start="\[\[" end="\]\]"
#
# syn match  funComment    "--.*$" contains=funTodo
# syn region funComment    start="--\[\[" end="\]\]" contains=funTodo
#
# hi def link funKeyword   Keyword
# hi def link funOperator  Operator
# hi def link funConstant  Constant
# hi def link funBuiltin   Identifier
# hi def link funFunction  Function
# hi def link funClass     PreProc
# hi def link funNumber    Number
# hi def link funString    String
# hi def link funComment   Comment
# hi def link funTodo      Todo
#
# let b:current_syntax = "fun"

#<fun-ftdetect.vim>
# au BufRead,BufNewFile *.fun setfiletype fun

# Pretty-print any .py: syntax colour, 3 columns, landscape (a2ps).
Print ?= $(HOME)/tmp
%.print: $(Print)/%.pdf ## make x.print: x.py -> ~/tmp/x.pdf, then open it
	open $<

$(Print)/%.pdf: %.py
	mkdir -p $(Print)
	a2ps -q -3 -r --prologue=color --pretty-print=python --line-numbers=1 \
	  --borders=no -M letter --header="" -o - $< | ps2pdf - $@
	echo $@
