# Reproduction report: TEAL matched-backbone CamVid claim (arXiv 2610.20881v1, Table 2)

## Verdict

**Inconclusive overall.**

- **1 px/img:** the claimed lead over the matched-backbone baselines is reproduced. It is *not falsified*, and the margin matches the paper's on the test split.
- **10 px/img:** the outcome depends on the evaluation split, and that split cannot be determined from public material:
  - **Test split:** the falsification criterion is met on the means.
  - **Val split:** it is not.
- **Absolute numbers:** at 1 px they are 5–8 mIoU below the paper for *every* method.

All numbers below are generated from raw JSON by `code/final_tables.py` (output: `reports/final_tables.md`). `code/verify_report_numbers.py` checks that the numbers quoted in this report and in the README exist in that output or in the paper.

## 1. The claim and the falsification criterion

- **Claim (Table 2, CamVid, 256², all methods on frozen DINOv3-base):**

  | | 1 px/img | 10 px/img |
  |---|---|---|
  | TEAL | 49.54 ± 0.37 | 55.93 ± 0.11 |
  | PixelPick | 47.07 ± 0.28 | 53.79 ± 0.27 |
  | 2-Stage eDALD | 45.88 ± 1.68 | 53.98 ± 0.57 |
  | Margin over best baseline | +2.47 | +1.95 |

- **Falsified if:** on CamVid with a matched DINOv3 backbone, the best baseline's mean comes within 1 mIoU of TEAL, or exceeds it, at either budget.
- **Metric:** mIoU at the final active-learning round.

## 2. What was run

- **Backbone and data:**
  - DINOv3 ViT-B/16 LVD-1689M (timm `vit_base_patch16_dinov3.lvd1689m`, an ungated re-host of the official weights), frozen.
  - Features cached once from blocks {2, 5, 8, 9, 10, 11}.
  - CamVid, SegNet-Tutorial split (367 train / 101 val / 233 test, 11 classes, void ignored), resized to 256×256 as in eDALD's code.
- **Shared by all methods:**
  - The same reconstructed **Mini-DPT** head: 64×64 decoder grid, DPT reassemble. Its 475,136 resampling parameters equal the paper's count exactly, as logged in every run.
  - The same training: warm-started each round, ≤10 epochs, Adam 1e-4, batch size 4, stop once epoch training accuracy ≥ 95%.
  - The same AL protocol: 10 rounds of m = round(0.1·N) (1 px) or round(1.0·N) (10 px) pixels. The final model is trained on 370 or 3670 labels.
- **TEAL:**
  - Two-level MaxHerding on native tokens: layers 8–11, per-layer standardization, RBF kernel with σ = 2 × median distance, k = 20 per image, keep half globally.
  - Margin uncertainty on decoder cells inside candidate tokens; the centre pixels of the most uncertain cells are queried.
- **PixelPick-DINO:** random first round, then margin on 256×256 predictions, ranked across the whole dataset.
- **2-Stage eDALD-DINO:**
  - eDALD's settings: 10k random candidate pixels per image, local herding 50, global herding keeping 0.5 with previously labelled pixels counted as covered.
  - Features are bilinearly upsampled DINOv3 tokens.
  - Scored with eBALD = entropy + BALD (5 MC-dropout passes, p = 0.2, in the head at query time).
- **Dense ceiling:** the same head trained 50 epochs on all labels.
- **Seeds:**
  - Main protocol: TEAL and PixelPick 0–9 at both budgets; eDALD 0–5 at 1 px and 0–9 at 10 px.
  - Fixed-10-epoch sensitivity protocol: TEAL and PixelPick 0–4, eDALD 0–2.
  - Each run evaluates its final head on **both** val and test.

## 3. Results, main protocol (paper's schedule)

### 1 px/img

| | Val (101) | Test (233) | Paper |
|---|---|---|---|
| TEAL (n=10) | 44.07 ± 3.12 | 41.96 ± 1.93 | 49.54 ± 0.37 |
| PixelPick (n=10) | 40.15 ± 2.38 | 39.49 ± 1.56 | 47.07 ± 0.28 |
| eDALD (n=6) | 39.45 ± 3.50 | 38.25 ± 1.72 | 45.88 ± 1.68 |
| TEAL − best baseline (PixelPick), Welch 95% CI | **+3.92 [+1.30, +6.54]** | **+2.46 [+0.81, +4.12]** | +2.47 |
| Within-1 criterion met? | no | no | |

- The lead differs from 0 on both splits (p = 0.006).
- On test the CI includes +1, so a lead above 1 is likely (p(gap = 1) = 0.080) but not established at 95%.

### 10 px/img

| | Val (101) | Test (233) | Paper |
|---|---|---|---|
| TEAL (n=10) | 55.77 ± 1.52 | 51.92 ± 1.22 | 55.93 ± 0.11 |
| PixelPick (n=10) | 53.81 ± 1.67 | 51.10 ± 0.89 | 53.79 ± 0.27 |
| eDALD (n=10) | 53.62 ± 1.82 | 51.17 ± 0.97 | 53.98 ± 0.57 |
| Best baseline | PixelPick | eDALD | |
| TEAL − best, Welch 95% CI | **+1.96 [+0.46, +3.47]** | **+0.75 [−0.28, +1.79]** | +1.95 |
| Bootstrap 95% CI (best baseline re-chosen per resample) | [+0.58, +2.98] | [−0.24, +1.45] | |
| CI includes 0? | no | **yes** | |
| Within-1 criterion met (mean gap < 1)? | **no** | **yes** | |
| Is the paper's +1.95 inside the CI? | yes (p = 0.984) | **no** (p = 0.026) | |

- **Test:** the criterion is met on the means, but a lead greater than 1 is not excluded (p(gap = 1) = 0.622).
- **Val:** consistent with the paper, but a gap of 1 or less is not excluded either (p(gap = 1) = 0.195).

### Dense ceiling

- Val 67.10 ± 0.30, test 60.02 ± 0.48 (3 seeds).
- Paper: 62.02, split not stated.

## 4. The evaluation-split issue (unresolved)

See `evidence/split_evidence.md` for quotes and line numbers.

- **TEAL's text** names no CamVid split. Its only relevant wording is "validation-set performance as the fully supervised reference".
- **eDALD**, whose protocol TEAL follows, evaluates CamVid on the **233-image test set**: its paper says "367 train and 233 test images", and its code sets `val_mode: 'test'`.
- **The dense ceiling** is closer on test (60.02) than on val (67.10) to the paper's 62.02. That is suggestive only, not proof.
- **What it decides:** at 10 px, the test-split result meets the falsification criterion and the val-split result does not. Results are therefore never pooled across splits.

## 5. Robustness

- **Seed count:**
  - **Leave-one-seed-out ranges:** 10 px test [+0.56, +1.00], 10 px val [+1.51, +2.18], 1 px test [+2.12, +2.92], 1 px val [+3.29, +4.40]. No conclusion hinges on a single seed.
  - **Why 3 seeds misled:** the first 3 seeds alone gave misleadingly small gaps (the initial 3-seed report), because seeds 0–2 were among TEAL's weakest draws.
  - **Spread vs the paper:** seed-to-seed std here is 1–3.5 mIoU, vs 0.1–0.4 in the paper's table.
- **Training protocol:** with a fixed 10 epochs and no early stop (separate runs, never pooled), the TEAL − best gaps are:

  | | Val | Test | Seeds |
  |---|---|---|---|
  | 1 px | +1.02 [−5.04, +7.07] | +1.33 [−1.72, +4.39] | 5 / 5 / 3 |
  | 10 px | +0.41 [−2.26, +3.07] | −0.17 [−1.55, +1.22] | 5 / 5 / 3 |

  The intervals are wide, and the advantage shrinks under this change.
- **Reproducibility controls:** TEAL seed 0 and eDALD seed 0 at 10 px were re-run on a fresh VM with the same code.

  | Control | Rerun (val / test) | Original (val / test) |
  |---|---|---|
  | TEAL s0 | 55.75 / 51.41 | 55.73 / 51.74 |
  | eDALD s0 | 53.89 / 52.05 | 54.02 / 52.84 |

  GPU training here isn't deterministic, so reruns aren't bit-identical; the differences are within seed noise.
- **Behavioural checks against the paper:**
  - **Token-edge share of queries** (`evidence/token_edge_check.txt`, from saved query files):
    - TEAL: 0.0% on token edges and 40.7% within 1 px, identical to the paper's TEAL row (0.0% / 40.7%).
    - eDALD-DINO: 65.6–67.1% / 92.1–93.1%, vs the paper's pixel-herding variant at 60.1% / 87.8%.
  - **Fraction of labelled tokens with more than one label:**
    - TEAL: 1.4–5.7% at 1 px (paper 2.0%) and 16.3–18.5% at 10 px (paper 29.8%).
    - eDALD: 0.0–0.3% at 1 px (paper 0.0%) and 0.7–1.0% at 10 px (paper 1.8%).
    - So TEAL's within-token refinement at 10 px is less frequent than the paper reports.

## 6. Deviations and assumptions (no official TEAL code exists)

- **Rounds, initialization and per-round budget:** taken from eDALD's released code (10 rounds, herding-only round 0, 0.1·N or 1.0·N per round).
- **Preprocessing:** eDALD's code (direct resize), not the "resize and center-crop" in both papers' text.
- **Head:** reconstructed from TEAL App. B, with fusion width 64. Initialization, LayerNorm and other details are not given in the paper.
- **Early stop:** checked once per epoch on the training accuracy at labelled pixels.
- **Void pixels:** never queried, for any method, matching eDALD's candidate filter.
- **TEAL details:**
  - Global herding runs only over currently unlabelled tokens and does not condition on previously labelled ones; the paper's formula has no such term.
  - Round 0 labels the valid cell centre nearest each herded token's centre.
- **PixelPick:** global ranking instead of per-image, since 0.1 px/img per round can't be split per image.
- **eDALD:**
  - Heads are trained without dropout; MC dropout is used only at acquisition, so all heads train identically.
  - Herding descriptors are the same DINOv3 layers 8–11 that TEAL uses.
- **Speed-up:** MaxHerding uses exact lazy greedy, verified identical to naive greedy (`evidence/lazy_herding_equivalence.txt`).
- **Seeds:** independent per method; seed s does not share selections across methods, so comparisons are unpaired (Welch).

## 7. Limitations

- **Split:** unresolved, as above.
- **Absolute gap:** the 5–8 mIoU shortfall at 1 px affects all methods. The most likely cause is head or training details the paper does not specify. Untested.
- **Scope:** only CamVid at 256² was tested; the paper's other datasets and 512² results were not.
- **Seed balance:** at 1 px, eDALD has 6 main-protocol seeds vs 10 for the others. It is not the best baseline at 1 px on either split.
- **Not bit-reproducible:** CUDA nondeterminism.
- **Features not included:** cached features and data are not in this repository (SHA-256 checksums of the re-extracted arrays are in `results/extra_10px/data_sha256.txt`; the scripts regenerate them). The first sweep's feature files were deleted with the VM, so they can't be byte-compared. The re-extracted features gave consistent control results.
- **Package versions:** the environment of the first sweep (2026-12-05) was not frozen to a file. It used the image `docker.io/pytorch/pytorch:2.15.0-cuda13.2-cudnn9-devel` plus `timm==1.0.31`, recorded from the session. The follow-up environment is in `results/extra_10px/pip_freeze.txt`.
- **No license:** none is attached to this repository yet; choosing one is up to the owner.

## 8. Compute

- **GPU:** one NVIDIA L40S.
- **Main and sensitivity sweeps (2026-12-05):** about 4 h of VM time including one VM that hung from host-RAM exhaustion and was replaced; about $10.
- **Extra eDALD seeds and controls (2026-12-06):** about 55 min, about $2.3.
- **Run time per eDALD run:** about 7 min alone; about 31–45 min when 3–6 ran concurrently, because of CPU contention.

## 9. History

- **2026-12-05, initial 3-seed report:** gaps +0.6 / −0.1 (1 px) and +1.3 / −0.5 (10 px), val/test.
- **2026-12-05, after more seeds:** 10 seeds for TEAL and PixelPick, plus the sensitivity protocol.
- **2026-12-06, 10 px follow-up:** added eDALD 10 px seeds 6–9 and controls. See `reports/REPORT_10px_followup_2026-12-06.md`.
- **2026-12-06, corrections during repository finalization:**
  - The TEAL seed-0 control's original val value is 55.73; an earlier draft wrongly gave 55.77.
  - TEAL's multi-label-token share is 1.4–5.7% across seeds; an earlier statement of 1.5–2.8% came from one seed.
