## main protocol (early stop at 95%)
| method | budget | n | val mIoU | test mIoU | paper |
|---|---|---|---|---|---|
| pixelpick | 1 | 10 | 40.15 ± 2.38 | 39.49 ± 1.56 | 47.07±0.28 |
| edald | 1 | 6 | 39.45 ± 3.50 | 38.25 ± 1.72 | 45.88±1.68 |
| teal | 1 | 10 | 44.07 ± 3.12 | 41.96 ± 1.93 | 49.54±0.37 |
| pixelpick | 10 | 10 | 53.81 ± 1.67 | 51.10 ± 0.89 | 53.79±0.27 |
| edald | 10 | 6 | 54.11 ± 1.02 | 51.36 ± 1.11 | 53.98±0.57 |
| teal | 10 | 10 | 55.77 ± 1.52 | 51.92 ± 1.22 | 55.93±0.11 |
| full | dense | 3 | 67.10 ± 0.30 | 60.02 ± 0.48 | 62.02 |
budget 1 val: TEAL - best baseline = +3.92
budget 1 test: TEAL - best baseline = +2.46
per-seed test: {'teal': [40.77, 41.01, 37.8, 43.12, 42.48, 43.44, 42.82, 44.97, 41.8, 41.35], 'pixelpick': [40.43, 40.39, 39.15, 36.38, 39.95, 39.23, 39.94, 42.31, 38.19, 38.99], 'edald': [40.0, 35.57, 38.33, 39.74, 38.96, 36.91]}
budget 10 val: TEAL - best baseline = +1.66
budget 10 test: TEAL - best baseline = +0.56
per-seed test: {'teal': [51.74, 49.67, 50.56, 52.29, 53.13, 53.18, 52.69, 51.34, 51.28, 53.3], 'pixelpick': [51.39, 49.0, 51.36, 51.1, 50.86, 52.04, 50.34, 51.7, 51.33, 51.92], 'edald': [52.84, 49.46, 51.07, 51.83, 51.3, 51.66]}
b1 val: TEAL-pixelpick = +3.92  95% CI [+1.30, +6.54]  p=0.006  (n=10 vs 10)
b1 val: TEAL-edald = +4.62  95% CI [+0.73, +8.51]  p=0.025  (n=10 vs 6)
b1 test: TEAL-pixelpick = +2.46  95% CI [+0.81, +4.12]  p=0.006  (n=10 vs 10)
b1 test: TEAL-edald = +3.71  95% CI [+1.67, +5.74]  p=0.002  (n=10 vs 6)
b10 val: TEAL-pixelpick = +1.96  95% CI [+0.46, +3.47]  p=0.013  (n=10 vs 10)
b10 val: TEAL-edald = +1.66  95% CI [+0.29, +3.03]  p=0.021  (n=10 vs 6)
b10 test: TEAL-pixelpick = +0.81  95% CI [-0.20, +1.82]  p=0.107  (n=10 vs 10)
b10 test: TEAL-edald = +0.56  95% CI [-0.74, +1.86]  p=0.366  (n=10 vs 6)
## no early stop (fixed 10 epochs)
| method | budget | n | val mIoU | test mIoU | paper |
|---|---|---|---|---|---|
| pixelpick | 1 | 5 | 41.84 ± 2.36 | 40.37 ± 1.90 | 47.07±0.28 |
| edald | 1 | 3 | 42.17 ± 2.90 | 39.18 ± 1.69 | 45.88±1.68 |
| teal | 1 | 5 | 43.18 ± 3.90 | 41.70 ± 2.25 | 49.54±0.37 |
| pixelpick | 10 | 5 | 54.21 ± 2.18 | 51.35 ± 0.87 | 53.79±0.27 |
| edald | 10 | 3 | 53.72 ± 2.09 | 50.59 ± 0.77 | 53.98±0.57 |
| teal | 10 | 5 | 54.62 ± 0.78 | 51.19 ± 1.01 | 55.93±0.11 |
budget 1 val: TEAL - best baseline = +1.02
budget 1 test: TEAL - best baseline = +1.33
per-seed test: {'teal': [42.22, 44.01, 40.67, 43.25, 38.36], 'pixelpick': [39.66, 42.59, 38.22, 42.15, 39.22], 'edald': [41.13, 38.2, 38.19]}
budget 10 val: TEAL - best baseline = +0.41
budget 10 test: TEAL - best baseline = -0.17
per-seed test: {'teal': [51.5, 50.93, 49.62, 51.54, 52.34], 'pixelpick': [51.5, 49.87, 52.11, 51.42, 51.86], 'edald': [49.84, 51.37, 50.54]}
b1 val: TEAL-pixelpick = +1.34  95% CI [-3.54, +6.23]  p=0.533  (n=5 vs 5)
b1 val: TEAL-edald = +1.02  95% CI [-5.04, +7.07]  p=0.690  (n=5 vs 3)
b1 test: TEAL-pixelpick = +1.33  95% CI [-1.72, +4.39]  p=0.342  (n=5 vs 5)
b1 test: TEAL-edald = +2.52  95% CI [-1.00, +6.05]  p=0.127  (n=5 vs 3)
b10 val: TEAL-pixelpick = +0.41  95% CI [-2.26, +3.07]  p=0.711  (n=5 vs 5)
b10 val: TEAL-edald = +0.90  95% CI [-3.81, +5.61]  p=0.537  (n=5 vs 3)
b10 test: TEAL-pixelpick = -0.17  95% CI [-1.55, +1.22]  p=0.789  (n=5 vs 5)
b10 test: TEAL-edald = +0.60  95% CI [-0.99, +2.19]  p=0.381  (n=5 vs 3)
