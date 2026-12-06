# TEAL CamVid reproduction (arXiv 2610.20881v1, Table 2, matched DINOv3 backbone)

An independent attempt to reproduce or falsify one claim from *"Pixels to Tokens: Token Space Efficient Active Learning for Low-Budget Semantic Segmentation"* (NeurIPS 2026). On CamVid at 256², with all methods on the same frozen DINOv3 backbone, the paper reports:

| | 1 px/img | 10 px/img |
|---|---|---|
| TEAL | 49.54 ± 0.37 | 55.93 ± 0.11 |
| PixelPick | 47.07 ± 0.28 | 53.79 ± 0.27 |
| 2-Stage eDALD | 45.88 ± 1.68 | 53.98 ± 0.57 |

**Falsification criterion:** the best baseline's mean comes within 1 mIoU of TEAL, or exceeds it, at either budget.

No official TEAL code exists. Everything here is a re-implementation from the paper, with the protocol taken from eDALD's released code.

## Verdict: inconclusive

- **1 px/img: the paper's margin reproduces (not falsified).**
  - TEAL − best baseline = **+2.46** on test, 95% CI [+0.81, +4.12]; the paper reports +2.47.
  - On val it is **+3.92**, CI [+1.30, +6.54].
  - Absolute mIoU is 5–8 points below the paper for all methods.
- **10 px/img: depends on the evaluation split, which is unresolved.**
  - **Test (233 images):** TEAL − best = **+0.75**, CI **[−0.28, +1.79]**. The criterion is met on the means and the CI includes 0. The paper's +1.95 lies outside the CI.
  - **Val (101 images):** TEAL − best = **+1.96**, CI **[+0.46, +3.47]**. The criterion is not met, and the result is consistent with the paper.
- **Which split the paper used can't be determined.** TEAL's text says "validation", but eDALD, whose protocol TEAL follows, evaluates CamVid on the 233-image test set. Evidence: `evidence/split_evidence.md`.

## Main results

Mean ± std over independent seeds, final AL round, mIoU %. Paper values are in the table above. Full tables, extra CIs and p-values: `reports/final_tables.md`.

**Main protocol (paper's schedule):**

| Budget | Method | Seeds | Val (101) | Test (233) |
|---|---|---|---|---|
| 1 px | TEAL | 10 | 44.07 ± 3.12 | 41.96 ± 1.93 |
| 1 px | PixelPick | 10 | 40.15 ± 2.38 | 39.49 ± 1.56 |
| 1 px | eDALD | 6 | 39.45 ± 3.50 | 38.25 ± 1.72 |
| 10 px | TEAL | 10 | 55.77 ± 1.52 | 51.92 ± 1.22 |
| 10 px | PixelPick | 10 | 53.81 ± 1.67 | 51.10 ± 0.89 |
| 10 px | eDALD | 10 | 53.62 ± 1.82 | 51.17 ± 0.97 |
| dense | Mini-DPT, all labels | 3 | 67.10 ± 0.30 | 60.02 ± 0.48 |

The paper's dense ceiling is 62.02. Val and test are never pooled, and neither is the fixed-10-epoch sensitivity protocol. Under that protocol the 10 px gaps are +0.41 on val and −0.17 on test.

See `REPORT.md` for the method details, every deviation, robustness checks and limitations.

## Repository layout

| Path | Contents |
|---|---|
| `REPORT.md` | Consolidated report: verdict, results, split issue, robustness, deviations, limitations |
| `reports/final_tables.md`, `reports/final_numbers.json` | Every number, regenerated from raw JSON by `code/final_tables.py` |
| `reports/REPORT_10px_followup_2026-12-06.md` | Historical record of the 10 px follow-up |
| `evidence/` | Split evidence (quotes and line refs), token-edge check from saved queries, lazy-herding equivalence test output |
| `code/al.py` | The whole pipeline: head, training, TEAL / PixelPick / eDALD acquisition, evaluation on val and test (exact version used for the 2026-12-06 runs) |
| `code/al_v1_used_for_existing_runs.py` | Exact version used for the 2026-12-05 runs; differs only in the output-only `--save_queries` flag |
| `code/prep_data.py`, `code/cache_feats.py` | CamVid preprocessing; DINOv3 feature caching |
| `code/final_tables.py`, `analyze_10px.py`, `robustness_10px.py`, `aggregate.py`, `verify_report_numbers.py` | Analysis and consistency checks |
| `code/test_herd.py` | Lazy vs naive MaxHerding equivalence test (needs CUDA) |
| `scripts/` | Sweep scripts that produced the runs (`sweep.sh`, `sweep2.sh`, `run_extra_edald.sh`) |
| `results/main_runs/` | Raw outputs of 2026-12-05: one `.json` per run (args, per-round mIoU on val and test, label counts and class histogram) plus `.log` and stdout |
| `results/extra_10px/` | Raw outputs of 2026-12-06: eDALD 10 px seeds 6–9 and two reproducibility controls (`*_repro`), with per-round queried pixels (`*_queries.npz`), data checksums, `pip_freeze.txt`, setup log, and the out-of-memory crash log of the first control attempt |

File naming: `<method>_b<budget>_s<seed>[_noes|_repro].json`. `_noes` = fixed 10 epochs (sensitivity); `_repro` = control rerun, excluded from statistics.

## Reproducing

**Requirements:**
- One CUDA GPU; runs used an NVIDIA L40S with 48 GB host RAM.
- Docker image `docker.io/pytorch/pytorch:2.15.0-cuda13.2-cudnn9-devel` (PyTorch 2.15), plus `pip install -r requirements.txt` (timm 1.0.31).
- The DINOv3 weights download automatically from the Hugging Face Hub (timm re-host); no token is needed.

```bash
git clone https://github.com/Devyanand27/teal-camvid-reproduction && cd teal-camvid-reproduction
pip install -r requirements.txt

# 1. Data: SegNet-Tutorial CamVid (367/101/233), resized to 256x256, void -> 255
git clone --depth 1 --filter=blob:none --sparse https://github.com/alexgkendall/SegNet-Tutorial
(cd SegNet-Tutorial && git sparse-checkout set CamVid)
python code/prep_data.py SegNet-Tutorial/CamVid data

# 2. Cache frozen DINOv3 ViT-B/16 features (about 1.7 GB of fp16 arrays, a few seconds on GPU)
python code/cache_feats.py data

# 3. One run (method: teal | pixelpick | edald | full; budget 1 or 10). Evaluates on val AND test.
python code/al.py --data data --out rerun --method edald --budget 10 --seed 6 --save_queries
#    add --no_early_stop --tag _noes for the fixed-10-epoch sensitivity protocol

# 4. Full sweeps, as originally run (WORKDIR = this checkout; outputs go to rerun/)
WORKDIR=$PWD bash scripts/sweep.sh && WORKDIR=$PWD bash scripts/sweep2.sh

# 5. Tables from raw results (needs numpy, scipy)
python code/final_tables.py results/main_runs results/extra_10px > reports/final_tables.md
python code/verify_report_numbers.py
```

**Run cost on an L40S:**
- A PixelPick run takes under a minute and a TEAL run a few minutes (up to about 6 min when several share the GPU).
- An eDALD run takes about 7 min alone (local herding over 10k candidate pixels in each of 367 images per round).
- Running more than about 4 eDALD runs concurrently on a 46 GB GPU can run out of GPU memory, and CPU contention makes concurrency slower than running them one after another.
- GPU training is not bit-deterministic, so reruns match the saved numbers only to within seed noise.

## Limitations

- The CamVid evaluation split behind the paper's Table 2 is unknown, and the 10 px verdict depends on it.
- The head and some training details are reconstructions. Absolute 1 px numbers are 5–8 mIoU below the paper for every method.
- Seed-to-seed spread is 1–3.5 mIoU, much larger than the paper's reported stds.
- Only CamVid at 256² was tested.
- The environment of the first sweep was not frozen to a file (image and timm version recorded above).
- Data and features are not included.
- No license has been chosen yet.

Paper: https://arxiv.org/abs/2610.20881v1 · eDALD code used as protocol reference: https://github.com/jn-kim/two-stage-edald (commit `e50ea06`).
