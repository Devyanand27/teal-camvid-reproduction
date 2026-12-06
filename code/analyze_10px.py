"""10 px/img CamVid comparison from raw per-seed JSONs. Splits and protocols are never pooled.

Usage: python analyze_10px.py <dir1> [<dir2> ...]  (JSON files named <method>_b<budget>_s<seed>[<tag>].json)
Protocol 'main' = no tag (95% early stop); 'noes' = tag _noes (fixed 10 epochs). '_repro' runs are controls, excluded.
"""
import json, glob, sys, os, collections, itertools
import numpy as np
from scipy import stats

rng = np.random.default_rng(0)
R = collections.defaultdict(dict)   # (protocol, method, budget) -> {seed: (val, test)}
for d in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        name = os.path.basename(f)[:-5]
        if name.endswith("_repro") or name.startswith("full"): continue
        j = json.load(open(f))
        proto = "noes" if j["args"].get("no_early_stop") else "main"
        assert name.endswith("_noes") == (proto == "noes"), name
        key = (proto, j["method"], j["budget"])
        assert j["seed"] not in R[key], f"duplicate seed {key} {j['seed']}"
        assert j["hist"][-1]["round"] == 9 and len(j["hist"]) == 10
        R[key][j["seed"]] = (j["final_val"], j["final_test"])

def welch(a, c):
    d = a.mean() - c.mean(); va, vc = a.var(ddof=1) / len(a), c.var(ddof=1) / len(c); se = np.sqrt(va + vc)
    df = (va + vc) ** 2 / (va ** 2 / (len(a) - 1) + vc ** 2 / (len(c) - 1))
    q = stats.t.ppf(0.975, df)
    return d, d - q * se, d + q * se, stats.ttest_ind(a, c, equal_var=False).pvalue

def boot_vs_best(T, P, E, B=20000):
    """bootstrap CI of mean(T) - max(mean(P), mean(E)) (the 'best baseline' is re-chosen in each resample)."""
    out = np.empty(B)
    for b in range(B):
        t = rng.choice(T, len(T)).mean(); p = rng.choice(P, len(P)).mean(); e = rng.choice(E, len(E)).mean()
        out[b] = t - max(p, e)
    return np.percentile(out, [2.5, 97.5])

for proto in ["main", "noes"]:
    print(f"\n=== protocol: {proto} ({'95% train-acc early stop, as in paper' if proto=='main' else 'fixed 10 epochs, sensitivity'}) ; budget 10 px/img ===")
    keys = {m: (proto, m, 10) for m in ["teal", "pixelpick", "edald"]}
    if not all(k in R for k in keys.values()): print("missing"); continue
    for m, k in keys.items(): print(f"  {m:9s} seeds={sorted(R[k])}")
    for si, split in enumerate(["val", "test"]):
        arr = {m: np.array([R[k][s][si] for s in sorted(R[k])]) for m, k in keys.items()}
        print(f"  --- {split} split ({'101 imgs' if split=='val' else '233 imgs'}) ---")
        for m in arr: print(f"    {m:9s} n={len(arr[m]):2d}  {arr[m].mean():.2f} ± {arr[m].std(ddof=1):.2f}")
        best = max(["pixelpick", "edald"], key=lambda m: arr[m].mean())
        for base in ["pixelpick", "edald"]:
            d, lo, hi, p = welch(arr["teal"], arr[base])
            print(f"    TEAL - {base:9s} = {d:+.2f}  Welch 95% CI [{lo:+.2f}, {hi:+.2f}]  p={p:.3f}" + ("  <- best baseline" if base == best else ""))
        lo, hi = boot_vs_best(arr["teal"], arr["pixelpick"], arr["edald"])
        d = arr["teal"].mean() - arr[best].mean()
        print(f"    TEAL - best baseline ({best}) = {d:+.2f}; bootstrap 95% CI (best re-chosen) [{lo:+.2f}, {hi:+.2f}]")
        print(f"    CI includes 0: {lo <= 0 <= hi};  within-1-mIoU criterion (best-baseline mean within 1 of TEAL or above): {d < 1.0}"
              f";  CI excludes the 1-mIoU line from above (TEAL lead >1 established): {lo > 1.0};  CI entirely <1: {hi < 1.0}")
        # seed-count robustness: leave-one-seed-out over all methods, and subsample to n=6 per method
        if split in ("val", "test"):
            ds = []
            for _ in range(5000):
                sub = {m: rng.choice(arr[m], min(6, len(arr[m])), replace=False) for m in arr}
                ds.append(sub["teal"].mean() - max(sub["pixelpick"].mean(), sub["edald"].mean()))
            ds = np.array(ds)
            print(f"    subsample n=6/method (5000 draws): TEAL-best median {np.median(ds):+.2f}, "
                  f"P(diff<1)={np.mean(ds<1):.2f}, P(diff<0)={np.mean(ds<0):.2f}")
