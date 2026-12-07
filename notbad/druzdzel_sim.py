# druzdzel_sim.py: the bingo effect, simulated.
# Independent cols, each a truncated Gaussian on [0,1] cut into 5
# bins; a row's state is its tuple of bins. Druzdzel (UAI'94): a few
# states get hit again and again. Here: how many states are hit
# five or more times, in R rows, as the columns' sd grows?
# Usage: python3 druzdzel_sim.py   -> druzdzel_sim.png/.pdf + table
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, BINS, REPS = 10_000, 5, 5
NS  = [5, 10, 20, 50, 100]
SDS = np.geomspace(0.003, 1.0, 16)
rng = np.random.default_rng(1)

def truncnorm(mu, sd, r):
  "Gaussian on [0,1] by rejection (no piling up at the edges)."
  out = np.empty(0)
  while len(out) < r:
    x = rng.normal(mu, sd, 4 * r)
    out = np.concatenate([out, x[(x >= 0) & (x < 1)]])
  return out[:r]

def busy(n, sd):
  """How many distinct states hold five or more of R rows? A state
  is a whole row of bin ids (unpacked: 5^n overflows everything)."""
  mus  = rng.uniform(.2, .8, n)
  rows = np.stack([np.floor(truncnorm(mu, sd, R) * BINS)
                   for mu in mus]).T.astype(np.uint8)
  _, counts = np.unique(rows, axis=0, return_counts=True)
  return (counts > 4).sum()

plt.figure(figsize=(6, 4))
print(f"{'':>6}" + "".join(f"{s:6.3f}" for s in SDS))
for n in NS:
  ys = [np.mean([busy(n, sd) for _ in range(REPS)]) for sd in SDS]
  plt.plot(SDS, ys, "o-", label=f"n={n}")
  print(f"n={n:<4}" + "".join(f"{y:6.0f}" for y in ys))
plt.xlabel("sd of every column")
plt.ylabel(f"states hit 5+ times (of {R:,} rows)")
plt.title(f"Druzdzel's bingo: the busy states (mean of {REPS} runs)")
plt.xscale("log"); plt.grid(alpha=.3); plt.legend()
plt.tight_layout()
plt.savefig("druzdzel_sim.png", dpi=150)
plt.savefig("druzdzel_sim.pdf")
print("wrote druzdzel_sim.png/.pdf")
