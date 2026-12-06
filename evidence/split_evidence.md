# Which CamVid split does TEAL's Table 2 use? Evidence (unresolved)

This file collects short quotes with exact sources. Full paper sources are not redistributed here.

## TEAL: arXiv 2610.20881v1 (LaTeX source `neurips_2026.tex` from https://arxiv.org/src/2610.20881v1)

- **Line 303, dataset description:**
  > "CamVid \cite{brostow2009semantic} contains urban driving scenes captured in daytime and dusk conditions, originally at $960 \times 720$ resolution, with 11 classes."
  - No image counts and no split are given for CamVid.
  - For Cityscapes and Pascal Context the same paragraph gives "training and … validation images", which are the standard evaluation sets of those datasets.
- **Line 308, implementation details:**
  > "We then use validation-set performance as the fully supervised reference."
- **What the source does not contain:** a grep of the whole source finds no other statement of the CamVid evaluation split, no supplementary code, and no code link.
- **Qualitative CamVid images (`qualitative_maps/camvid/*` in the source tarball):** `0006R0_f03330`, `0001TP_007710` and `0016E5_01590` are all in the SegNet-Tutorial **train** list (`CamVid/train.txt`). These figures therefore say nothing about val vs test.

## eDALD (Kim et al.): the protocol TEAL builds on (arXiv 2510.22229, NeurIPS 2025)

- **Paper source `neurips_2025.tex`, line 640:**
  > "**CamVid**: An urban driving dataset with $367$ train and $233$ test images, each labeled into 11 classes. All images are center-cropped to $256\times256$."
- **Official code** (https://github.com/jn-kim/two-stage-edald, commit `e50ea066e3fdf70fb01335d71f818c3e0e159ac1`):
  - `configs/dataset_config.yaml`, camvid entry: `val_mode: 'test'`
  - `dataloader/universal.py`, line 179: `return {"ade": "test", "camvid": "test", "cityscapes": "val", "pascal": "val"}.get(self.dataset_name, "val") if val else "train"`
- **Inconsistency inside eDALD:** its CamVid preprocessing script (`preprocess/camvid.py`) resizes directly to 256×256 rather than centre-cropping as the paper says. This repository follows the code.

## Cross-check that does not decide the question

TEAL's re-run eDALD-DDPM numbers (Table 1) don't match eDALD's published ones, so TEAL didn't reuse eDALD's results:

| | TEAL Table 1 | eDALD paper (test split) |
|---|---|---|
| CamVid, 1 px | 34.15 | 36.12 |
| Dense ceiling | 58.27 | 52.22 |

This does not identify TEAL's split.

## The dense-ceiling proximity is not proof

This reproduction's dense ceiling is 67.10 on val and 60.02 on test; the paper reports 62.02. Test is closer, but the head is a reconstruction, so this is suggestive only.

## Conclusion

TEAL inherits a protocol whose CamVid evaluation set is **test** (233 images), while TEAL's own text uses the word **validation**. The split behind TEAL's Table 2 cannot be determined from public material. This repository therefore reports val and test separately everywhere.
