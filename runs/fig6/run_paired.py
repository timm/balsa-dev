#!/usr/bin/env python3
# For every set in runs/*.dat, run enuf on that file's own folds.
import glob, os, subprocess, sys, multiprocessing as mp
RUNS = os.path.expanduser("~/gh/balsa-dev/runs")
HERE = os.path.dirname(os.path.abspath(__file__))
MOOT = os.path.expanduser("~/gits/moot")
mode = sys.argv[1]
DATS = (["se61-yue.dat", "nose39-yue.dat"] if mode == "cls"
        else ["reg56.dat", "sereg.dat"])
ROOT = {"se61-yue.dat": "classify", "nose39-yue.dat": "classify",
        "reg56.dat": "regression", "sereg.dat": "optimize"}

jobs = []
for d in DATS:
  p = f"{RUNS}/{d}"
  keys, lines = [], {}
  for ln in open(p):
    if "|" not in ln: continue
    k = ln.split("|")[0]
    lines.setdefault(k, []).append(ln)
    if k not in keys: keys.append(k)
  for k in keys:
    csvp = f"{MOOT}/{ROOT[d]}/{k}.csv"
    if not os.path.exists(csvp):
      hits = glob.glob(f"{MOOT}/{ROOT[d]}/**/{os.path.basename(k)}.csv",
                       recursive=True)
      if not hits: continue
      csvp = hits[0]
    tmp = f"/tmp/folds_{mode}_{os.path.basename(k)}.txt"
    open(tmp, "w").writelines(lines[k])
    jobs.append((csvp, tmp))

def go(j):
  csvp, tmp = j
  r = subprocess.run(["python3", "-B", f"{HERE}/enuf_paired.py", mode,
                      csvp, tmp], capture_output=True, text=True)
  return r.stdout.strip(), r.stderr[-200:] if r.returncode else ""

if __name__ == "__main__":   # py3.14 spawns, so guard the pool
 with mp.get_context("fork").Pool(8) as pool:
  ok = bad = 0
  with open(f"{HERE}/paired_{mode}.txt", "w") as out:
    for r, e in pool.imap_unordered(go, jobs):
      if r: out.write(r + "\n"); ok += 1
      elif e: bad += 1
      print(".", end="", file=sys.stderr, flush=True)
 print(f"\n{mode}: {ok} ok, {bad} failed, of {len(jobs)} sets",
       file=sys.stderr)
