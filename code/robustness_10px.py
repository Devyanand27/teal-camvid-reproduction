"""Robustness of the 10 px TEAL - best-baseline gap (main protocol only; splits separate)."""
import json, glob, os, sys, numpy as np
from scipy import stats
R = {}
for d in sys.argv[1:]:
    for f in glob.glob(os.path.join(d, "*_b10_s*.json")):
        n = os.path.basename(f)[:-5]
        if n.endswith("_repro") or n.endswith("_noes"): continue
        j = json.load(open(f)); R.setdefault(j["method"], {})[j["seed"]] = (j["final_val"], j["final_test"])
for si, sp in enumerate(["val", "test"]):
    A = {m: np.array([R[m][s][si] for s in sorted(R[m])]) for m in ["teal", "pixelpick", "edald"]}
    gaps = []
    for m in A:  # drop each single seed of each method in turn
        for i in range(len(A[m])):
            B = dict(A); B[m] = np.delete(A[m], i)
            gaps.append(B["teal"].mean() - max(B["pixelpick"].mean(), B["edald"].mean()))
    full = A["teal"].mean() - max(A["pixelpick"].mean(), A["edald"].mean())
    # median-based gap (robust to one outlier seed)
    med = np.median(A["teal"]) - max(np.median(A["pixelpick"]), np.median(A["edald"]))
    # is the paper's +1.95 consistent? Welch test of H0: TEAL - best = 1.95 (best = baseline with higher mean)
    best = max(["pixelpick", "edald"], key=lambda m: A[m].mean())
    a, c = A["teal"], A[best]; se = np.sqrt(a.var(ddof=1)/len(a) + c.var(ddof=1)/len(c))
    df = se**4 / ((a.var(ddof=1)/len(a))**2/(len(a)-1) + (c.var(ddof=1)/len(c))**2/(len(c)-1))
    t195 = (a.mean() - c.mean() - 1.95) / se; p195 = 2 * stats.t.sf(abs(t195), df)
    t1 = (a.mean() - c.mean() - 1.0) / se; p1 = 2 * stats.t.sf(abs(t1), df)
    print(f"{sp}: gap {full:+.2f} | leave-one-seed-out range [{min(gaps):+.2f}, {max(gaps):+.2f}] | median-based gap {med:+.2f}"
          f" | H0 gap=1.95 (paper): p={p195:.3f} | H0 gap=1.0: p={p1:.3f} | TEAL wins? per-method seed ranks: "
          f"TEAL>best-baseline in {np.mean(a[:,None] > c[None,:]):.0%} of cross-seed pairs")
