"""Consistency check: numbers quoted in README.md / REPORT.md must match the regenerated results.

1. Structured check: every README results row is compared with reports/final_numbers.json (main protocol).
2. Loose check: every number with 2 decimals in README.md and REPORT.md must appear in reports/final_tables.md,
   in evidence/*, or in the list of paper-reported values below. Exit code 1 on any mismatch.
Run from the repository root after code/final_tables.py.
"""
import json, re, glob, sys

J = json.load(open("reports/final_numbers.json"))
bad = []
# 1. structured: README main table rows
for line in open("README.md"):
    m = re.match(r"\|\s*(1|10) px\s*\|\s*(TEAL|PixelPick|eDALD)\s*\|\s*(\d+)\s*\|\s*([\d.]+) ± ([\d.]+)\s*\|\s*([\d.]+) ± ([\d.]+)\s*\|", line)
    if m:
        b, meth, n = m.group(1), m.group(2).lower(), int(m.group(3)); vals = list(map(float, m.groups()[3:]))
        r = J[f"main/b{b}/{meth}"]
        exp = [r["val_mean"], r["val_std"], r["test_mean"], r["test_std"]]
        if n != len(r["seeds"]) or any(abs(a - round(e, 2)) > 1e-9 for a, e in zip(vals, exp)):
            bad.append(f"README row mismatch: {line.strip()}  expected n={len(r['seeds'])} {[round(e,2) for e in exp]}")
        else:
            print(f"ok README row {b} px {meth}: n={n} {vals}")
# gaps quoted in README verdict
for sp, b in [("test", 10), ("val", 10), ("test", 1), ("val", 1)]:
    g = J[f"main/b{b}/{sp}/gap"]; s = f"{g['gap']:+.2f}"; ci = f"[{g['ci'][0]:+.2f}, {g['ci'][1]:+.2f}]".replace("-", "−")
    txt = open("README.md").read() + open("REPORT.md").read()
    if s not in txt or ci not in txt: bad.append(f"gap/CI for {b}px {sp} not quoted as {s} {ci}")
    else: print(f"ok gap {b} px {sp}: {s} {ci}")
# 2. loose
PAPER = {"49.54", "47.07", "45.88", "55.93", "53.79", "53.98", "62.02", "0.37", "0.28", "1.68", "0.11", "0.27", "0.57",
         "2.47", "1.95", "36.12", "34.15", "58.27", "52.22", "60.1", "87.8", "29.8"}
pool = open("reports/final_tables.md").read() + "".join(open(f).read() for f in glob.glob("evidence/*"))
pool = pool.replace("−", "-")
for f in ["README.md", "REPORT.md"]:
    for num in set(re.findall(r"(?<![\d.])\d+\.\d{2}(?![\d])", open(f).read().replace("−", "-"))):
        if num in PAPER: continue
        if num not in pool: bad.append(f"{f}: {num} not found in final_tables/evidence/paper list")
if bad:
    print("\nFAILED:"); [print(" -", b) for b in bad]; sys.exit(1)
print("\nALL CHECKS PASSED")
