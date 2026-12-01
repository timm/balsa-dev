# rivals.mk: Python learners on balsa's cached folds (included by
# ../Makefile). Each writes out/<learner>/<Task>/<set>.txt in the same
# line format as balsa: learner task set rep fold metric value secs.
#   make run Learners="balsa lgbm"           # J jobs at once
#   make run Learners=tabicl J=2             # heavy: few at a time
# the tabicl venv when this machine has one (it also has lightgbm), else
# the python3 on PATH.
RivalPy ?= $(shell p=$(HOME)/.venvs/tabicl/bin/python; [ -x $$p ] && echo $$p || command -v python3)

out/lgbm/%.txt: $(Moot)/%.csv cache/%.ids rivals/lgbm.py rivals/folds.py
	mkdir -p $(@D)
	$(RivalPy) -B rivals/lgbm.py $< cache/$*.ids > $@

out/tabicl/%.txt: $(Moot)/%.csv cache/%.ids rivals/tabicl.py rivals/lgbm.py rivals/folds.py
	mkdir -p $(@D)
	$(RivalPy) -B rivals/tabicl.py $< cache/$*.ids > $@
