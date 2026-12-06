import json, glob, sys, numpy as np, collections
d = sys.argv[1]; suf = sys.argv[2] if len(sys.argv) > 2 else ""
R = collections.defaultdict(lambda: collections.defaultdict(list))
for f in sorted(glob.glob(f"{d}/*.json")):
    j = json.load(open(f)); name = f.split("/")[-1][:-5]
    parts = name.split("_"); 
    if (suf and not name.endswith(suf)) or (not suf and len(parts) != 3): continue
    if j["method"] == "full": R[("full", 0)]["val"].append(j["val"]); R[("full", 0)]["test"].append(j["test"]); continue
    R[(j["method"], j["budget"])]["val"].append(j["final_val"]); R[(j["method"], j["budget"])]["test"].append(j["final_test"])
paper = {("pixelpick",1):"47.07±0.28",("edald",1):"45.88±1.68",("teal",1):"49.54±0.37",("pixelpick",10):"53.79±0.27",("edald",10):"53.98±0.57",("teal",10):"55.93±0.11",("full",0):"62.02"}
print("| method | budget | n | val mIoU | test mIoU | paper |\n|---|---|---|---|---|---|")
for k in [("pixelpick",1),("edald",1),("teal",1),("pixelpick",10),("edald",10),("teal",10),("full",0)]:
    if k not in R: continue
    v, t = np.array(R[k]["val"]), np.array(R[k]["test"])
    print(f"| {k[0]} | {k[1] or 'dense'} | {len(v)} | {v.mean():.2f} ± {v.std(ddof=1) if len(v)>1 else 0:.2f} | {t.mean():.2f} ± {t.std(ddof=1) if len(t)>1 else 0:.2f} | {paper[k]} |")
for b in [1, 10]:
    for sp in ["val", "test"]:
        if ("teal", b) in R and ("edald", b) in R and ("pixelpick", b) in R:
            te = np.mean(R[("teal", b)][sp]); best = max(np.mean(R[("edald", b)][sp]), np.mean(R[("pixelpick", b)][sp]))
            print(f"budget {b} {sp}: TEAL - best baseline = {te-best:+.2f}")
    print("per-seed test:", {m: [round(x,2) for x in R[(m,b)]["test"]] for m in ["teal","pixelpick","edald"] if (m,b) in R})
# Welch 95% CI of TEAL minus each baseline (independent seeds)
from scipy import stats
for b in [1, 10]:
    for sp in ["val", "test"]:
        for base in ["pixelpick", "edald"]:
            if ("teal", b) not in R or (base, b) not in R: continue
            a = np.array(R[("teal", b)][sp]); c = np.array(R[(base, b)][sp])
            if len(a) < 2 or len(c) < 2: continue
            d = a.mean() - c.mean(); va, vc = a.var(ddof=1)/len(a), c.var(ddof=1)/len(c); se = np.sqrt(va+vc)
            df = (va+vc)**2 / (va**2/(len(a)-1) + vc**2/(len(c)-1)); tq = stats.t.ppf(0.975, df)
            p = stats.ttest_ind(a, c, equal_var=False).pvalue
            print(f"b{b} {sp}: TEAL-{base} = {d:+.2f}  95% CI [{d-tq*se:+.2f}, {d+tq*se:+.2f}]  p={p:.3f}  (n={len(a)} vs {len(c)})")
