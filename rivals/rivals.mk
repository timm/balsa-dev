# rivals.mk: Python learners on balsa's cached folds (included by
# ../Makefile). Each writes out/<learner>/<Task>/<set>.txt in the same
# line format as balsa: learner task set rep fold metric value secs.
#   make run Learners="balsa lgbm"           # J jobs at once
#   make run Learners=tabicl J=2             # heavy: few at a time
Venv ?= $(HOME)/.venvs/tabicl
# the tabicl venv when this machine has one (it also has lightgbm), else
# the python3 on PATH.
RivalPy ?= $(shell p=$(Venv)/bin/python; [ -x $$p ] && echo $$p || command -v python3)

out/lgbm/%.txt: $(Moot)/%.csv cache/%.ids rivals/lgbm_rig.py rivals/folds.py
	mkdir -p $(@D)
	$(RivalPy) -B rivals/lgbm_rig.py $< cache/$*.ids > $@

out/tabicl/%.txt: $(Moot)/%.csv cache/%.ids rivals/tabicl_rig.py rivals/folds.py
	mkdir -p $(@D)
	$(RivalPy) -B rivals/tabicl_rig.py $< cache/$*.ids > $@


rivals-install: ## python venv for the rivals: tabicl, lightgbm, numpy
	[ -x $(Venv)/bin/python ] || python3 -m venv $(Venv)
	$(Venv)/bin/pip install -q --upgrade pip tabicl lightgbm numpy
	$(Venv)/bin/python -c 'import lightgbm' && \
	  $(Venv)/bin/python -c 'import tabicl' && echo "rivals ready: $(Venv)"
