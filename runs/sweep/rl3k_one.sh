#!/bin/bash
# one RL job: "set labels" -> one line in rl3k.txt
set -- $1
cd /Users/timm/gh/balsa-dev/binplan
out=$(OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TQDM_DISABLE=1 ~/.venvs/alibi/bin/python -B binplan_eg.py --file ~/gits/moot/optimize/$1.csv --labels $2 --rlsteps 3000 --rlline 2>&1 | tail -1)
echo "$out" >> /Users/timm/gh/balsa-dev/runs/sweep/rl3k.txt
