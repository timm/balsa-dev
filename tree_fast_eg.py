# tree_eg, with tree_fast swapped in as the learner.
import sys, runpy, tree_fast
sys.modules["tree"] = tree_fast
runpy.run_path("tree_eg.py", run_name="__main__")
