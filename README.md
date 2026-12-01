# balsa-dev : where the mess lives

Development home of [balsa](https://github.com/timm/balsa), a
one-file Lua tabular learner (forests, regression, active learning).
The rock ships `balsa.lua` and `balsa_eg.lua`; this repo holds
everything else: the paper's rigs, the rivals, every score, and the
chart and table code.

| file / dir         | what                                             |
|--------------------|--------------------------------------------------|
| `balsa.lua`        | the learner (shipped)                            |
| `balsa_eg.lua`     | tests, AUC, folds cache, `--run` (shipped)       |
| `balsa_paper.lua`  | paper rigs: `--replay`, `--regreplay`, `--optimize` |
| `rivals/`          | LightGBM, TabICL on balsa's cached folds         |
| `tree.py`          | the Python twin the paper prints                 |
| `runs/`            | recorded scores and folds behind every figure    |
| `*.py` (top level) | figure and table generators for the paper        |
| `*.lisp`           | the Lisp twin                                    |
| `CONTRIBUTE.md`    | the Lua conventions                              |
| `TODO.md`          | what is done, what is next                       |

    make                 help
    make test            balsa's tests, under luajit and lua
    make demo            1 and 30 trees, 5x2 folds, Demo=file.csv
    make cache           fold ids per set (Task=classify|regression|optimize)
    make run             Learners="balsa lgbm tabicl" on every set, J jobs
    make rivals-install  python venv (~/.venvs/tabicl) for the rivals
    make package         copy the shipped Lua + docs into ../balsa
    make reg             every generated number in the paper (Paper=dir)
    make look            render the Lua 3-up, open it

Data is [moot](https://github.com/timm/moot), expected in
`~/gits/moot` (`Moot=dir` to change). Every learner writes one line
per fold, `learner task set rep fold metric value secs`, into
`out/<learner>/<Task>/<set>.txt`, all on the same `cache/` folds.
The older recorded runs in `runs/*.dat` are
`data|scores|secs|test row ids`; `luajit balsa_paper.lua --replay F.dat`
re-scores balsa on exactly those folds.

(c) 2026 Tim Menzies <timm@ieee.org>, MIT license.
