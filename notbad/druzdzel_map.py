# druzdzel_map.py: the bingo effect as a heat map.
# A log-staggered grid over (n, sd); each cell averages REPS trials;
# each trial draws fresh random column means, generates R rows of n
# truncated Gaussians cut into 5 bins, and counts states holding 5+
# rows (DBSCAN's minPts rule: busy = n+1 hits or more). Truncated
# normals come from the inverse CDF (exact, no
# rejection loop), so big grids stay affordable.
# Usage: python3 druzdzel_map.py [REPS]   -> druzdzel_map.png/.pdf
import sys, time
import numpy as np, matplotlib
from scipy.special import ndtr, ndtri
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, BINS   = 10_000, 5
REPS      = int(sys.argv[1]) if len(sys.argv) > 1 else 16
NS        = np.unique(np.geomspace(2, 100, 100).round().astype(int))
SDS       = np.geomspace(0.003, 1.0, 100)
rng       = np.random.default_rng(1)

def busy(n, sd):
  "One trial: random means; R rows via inverse-CDF truncnorm."
  mus = rng.uniform(.2, .8, n)[:,None]
  lo, hi = ndtr(-mus/sd), ndtr((1-mus)/sd)
  u   = rng.uniform(lo, hi, (n, R))
  x   = mus + sd * ndtri(u)
  rows = np.clip((x * BINS).astype(np.int8), 0, BINS-1).T
  _, counts = np.unique(rows, axis=0, return_counts=True)
  return (counts > n).sum()        # DBSCAN's rule: n+1 hits or more

t0 = time.time()
Z  = np.zeros((len(NS), len(SDS)))
for i, n in enumerate(NS):
  for j, sd in enumerate(SDS):
    Z[i,j] = np.mean([busy(n, sd) for _ in range(REPS)])
  if i % 10 == 0:
    done = (i+1) * len(SDS) * REPS
    print(f"n={n:3}  {time.time()-t0:5.0f}s  "
          f"{done:,} trials", flush=True)

np.save('druzdzel_Z.npy', Z)
np.save('druzdzel_axes.npy', np.array([len(NS), len(SDS)]))
np.save('druzdzel_NS.npy', NS); np.save('druzdzel_SDS.npy', SDS)
plt.figure(figsize=(6.5, 4.5))
plt.gca().set_facecolor("0.88")
p = plt.pcolormesh(SDS, NS, np.ma.masked_less(Z, 0.5),
                   cmap="viridis", shading="nearest",
                   norm=matplotlib.colors.LogNorm(vmin=0.5))
plt.colorbar(p, label=f"states hit n+1 or more times (mean of {REPS})")
plt.xscale("log"); plt.yscale("log")
plt.xlabel("sd of every column"); plt.ylabel("n = number of columns")
plt.title(f"Druzdzel's bingo: {len(NS)}x{len(SDS)} cells, "
          f"{R:,} rows, 5 bins, busy = n+1 hits")
plt.tight_layout()
plt.savefig("druzdzel_map.png", dpi=150)
plt.savefig("druzdzel_map.pdf")
print(f"wrote druzdzel_map.png/.pdf  "
      f"({len(NS)*len(SDS):,} cells x {REPS} reps, "
      f"{time.time()-t0:.0f}s)")
