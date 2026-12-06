# TEAL (arXiv 2610.20881v1) CamVid matched-backbone claim: 10 px/img follow-up

Date: 2026-12-06. Historical record of the 10 px follow-up; the consolidated report is `REPORT.md`.

> Path mapping in this repository: `results/` → `results/main_runs/`, `results_extra/` → `results/extra_10px/`, `results_extra/al_used.py` → `results/extra_10px/al_used_on_vm.py`, run scripts → `scripts/`. Numbers here were re-checked against `reports/final_tables.md` on 2026-12-06; one control value was corrected (marked below). Bootstrap CIs are Monte Carlo (20,000 resamples) and can differ by ±0.01 from `reports/final_tables.md`.

## Verdict for 10 px/img: inconclusive

- **Test split (233 images):** TEAL − best baseline = **+0.75 mIoU**, Welch 95% CI **[−0.28, +1.79]**. The interval includes 0, and the point estimate is below 1, so the within-1 falsification criterion is met on the means. But the CI also extends above 1, so a TEAL lead greater than 1 mIoU is not excluded. The paper's own margin (+1.95) lies outside the CI (Welch test of gap = 1.95: p = 0.026).
- **Val split (101 images):** TEAL − best baseline = **+1.96**, CI **[+0.46, +3.47]**. The interval excludes 0 and the criterion is **not** met. This is consistent with the paper's +1.95 (p = 0.98), but a gap of ≤1 is not excluded either (p = 0.195).
- **Unresolved:** which split the paper's Table 2 used. That decides between these two outcomes. See "Split evidence" below.

## 1. Inventory (from raw JSON args and logs, not the summary)

Each run trains once and evaluates the same final-round head on **both** val (SegNet `val`, 101 images) and test (SegNet `test`, 233 images). So val and test numbers always come from the same runs.

| Protocol | Method | 1 px seeds | 10 px seeds |
|---|---|---|---|
| main (95% early stop) | TEAL | 0–9 | 0–9 |
| main | PixelPick | 0–9 | 0–9 |
| main | eDALD | 0–5 | 0–5 (`results/`) + **6–9 new** (`results_extra/`) |
| noES (fixed 10 epochs) | TEAL / PixelPick | 0–4 | 0–4 |
| noES | eDALD | 0–2 | 0–2 |
| controls (excluded from stats) | TEAL s0, eDALD s0 reruns | – | `*_repro` |

- **Runs checked in every JSON:** 10 rounds, final round index 9, 3670 labels at 10 px (370 at 1 px), lr 1e-4, epochs 10. eDALD runs use 10000 candidates, 50 picked per image, keep_global 0.5, 5 MC-dropout samples at p = 0.2.
- **Code versions:**
  - The existing runs used `code/al_v1_used_for_existing_runs.py` (sha256 64c8e10b…).
  - eDALD seeds 0–2 (main) ran from a version that differed only by not yet having the `--no_early_stop`/`--tag` flags, which are off by default.
  - The new runs used `code/al.py` (sha256 62b8721a…). It differs from v1 only in an output-only `--save_queries` flag (diff: 4 lines).

## 2. Split evidence

- **TEAL paper (LaTeX source):**
  - For CamVid it gives no image counts and never names a split.
  - "Validation" appears only for Cityscapes and Pascal Context, whose standard evaluation sets are called val, and in "we then use validation-set performance as the fully supervised reference".
  - It has no supplementary material beyond the appendix and publishes no code.
  - The qualitative CamVid images (0006R0_f03330, 0001TP_007710, 0016E5_01590) are all in the SegNet **train** split, so they carry no information about val vs test.
- **eDALD paper (arXiv 2510.22229 source, line 640):** "CamVid: An urban driving dataset with 367 train and **233 test** images".
- **eDALD official code:** `configs/dataset_config.yaml` sets `camvid: val_mode: 'test'`, and `dataloader/universal.py` `_get_mode` maps camvid evaluation to `test`.
- **TEAL's re-run eDALD-DDPM numbers don't match eDALD's published ones:** 34.15 vs 36.12 at 1 px, and a ceiling of 58.27 vs 52.22. So TEAL didn't simply copy eDALD's numbers, and the match can't be used to infer the split.
- **Conclusion:** TEAL builds on eDALD's protocol, which evaluates CamVid on **test**, while TEAL's own text says "validation". **Unresolved.** The dense-ceiling similarity (my test ceiling 60.0 vs the paper's 62.02) is not treated as proof.

## 3. Compute: estimate vs actual

- **Estimate:** 4 new seeds plus 2 controls, concurrent on one L40S. About 40–55 min of runs plus about 10 min of setup, roughly $3 at $2.52/h.
- **Actual:**
  - The 4 seeds took 2682–2689 s each, running concurrently.
  - The eDALD control ran out of GPU memory as the 6th concurrent process (log kept as `crashed_OOM_*`). Rerun alone, it took 421 s.
  - VM time was about 55 min, roughly $2.3.
  - Run alone, an eDALD run takes about 7 min, so CPU contention made concurrency slower than running the seeds one after another.

## 4. 10 px results, main protocol (paper's schedule), all available seeds

| | Val (101) | Test (233) | Paper |
|---|---|---|---|
| TEAL (n=10) | 55.77 ± 1.52 | 51.92 ± 1.22 | 55.93 ± 0.11 |
| PixelPick (n=10) | 53.81 ± 1.67 | 51.10 ± 0.89 | 53.79 ± 0.27 |
| eDALD (n=10) | 53.62 ± 1.82 | 51.17 ± 0.97 | 53.98 ± 0.57 |
| Best baseline | PixelPick | eDALD | |
| TEAL − best, Welch 95% CI | +1.96 [+0.46, +3.47] | +0.75 [−0.28, +1.79] | +1.95 |
| Bootstrap 95% CI (best re-chosen per resample) | [+0.59, +2.99] | [−0.24, +1.44] | |
| CI includes 0? | no | **yes** | |
| Within-1 criterion met (mean gap < 1)? | **no** | **yes** | |
| Is the paper's +1.95 inside the CI? | yes | **no** (p = 0.026) | |

- **New eDALD seeds 6–9:** test 50.18 / 50.42 / 51.88 / 51.02; val 52.95 / 49.76 / 56.24 / 52.59.
- **Effect of the new seeds:** they lowered eDALD's mean (test 51.36 → 51.17, val 54.11 → 53.62), which widened the gap. The test CI is still [−0.28, +1.79].

## 5. Robustness (main protocol; splits and protocols never pooled)

- **Leave-one-seed-out:** dropping any single seed from any method moves the gap within [+0.56, +1.00] on test and [+1.51, +2.18] on val. So each split's qualitative status doesn't hinge on one seed. On test the gap never exceeds 1.00.
- **Median-based gap:** test +0.67, val +1.68.
- **Subsampling to 6 seeds per method:** P(gap < 1) = 0.90 on test vs 0.08 on val. Small seed counts can't create a >1 lead on test, nor remove it on val.
- **Training-protocol sensitivity (no early stop, fixed 10 epochs; 5/5/3 seeds; a separate protocol, not pooled):**
  - test: −0.17, CI [−1.55, +1.22]
  - val: +0.41, CI [−2.26, +3.07]
  - The val advantage seen under the main protocol does not survive this change, but that comparison has few seeds and wide intervals.
- **Reproducibility controls on the fresh VM** (same code, timm 1.0.31, same data pipeline):
  - TEAL s0: 55.75 / 51.41 vs original 55.73 / 51.74 (corrected 2026-12-06; an earlier draft wrongly quoted the 10-seed val mean 55.77 as the seed-0 value)
  - eDALD s0: 53.89 / 52.05 vs original 54.02 / 52.84
  - Runs aren't bit-exact (GPU training isn't deterministic), but the differences are within seed-level noise.

## 6. Files

- **Raw data:**
  - `results/*.json`, `results/*.log`, `results/stdout*.txt` (original runs)
  - `results_extra/edald_b10_s{6,7,8,9}.json|.log`, `results_extra/*_queries.npz`, with queried pixels per round as (img, y, x)
  - `results_extra/data_sha256.txt` and `results_extra/pip_freeze.txt`
- **Code:**
  - `code/al.py`, `code/al_v1_used_for_existing_runs.py`, `code/run_extra_edald.sh`
  - `code/analyze_10px.py`, `code/robustness_10px.py`
- **Analysis outputs:** `results_extra/analysis_10px.txt`, `results_extra/robustness_10px.txt`
- **Rerun command for one seed** (with cached features in /root/data):
  `python code/al.py --method edald --budget 10 --seed <s> --save_queries --out results_extra`
