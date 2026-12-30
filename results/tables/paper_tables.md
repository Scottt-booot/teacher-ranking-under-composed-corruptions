# CIFAR-10.1 v6 · Three paired seeds

Gaps use AR minus A. Brackets give 95% paired image intervals at fixed weights. Each family weights conditions equally.

## Accuracy differences (pp)

| Family | Teacher gap | Student gap | A vs CE | AR vs CE |
| --- | --- | --- | --- | --- |
| clean | -1.05 [-2.40, 0.25] | -0.73 [-1.58, 0.12] | 3.08 [2.15, 4.02] | 2.35 [1.45, 3.23] |
| single | 4.43 [3.70, 5.16] | 2.02 [1.55, 2.50] | -3.87 [-4.49, -3.29] | -1.84 [-2.40, -1.31] |
| chain | 7.66 [6.88, 8.43] | 3.49 [3.01, 3.99] | -5.91 [-6.52, -5.28] | -2.42 [-2.95, -1.87] |

## Forward minus reverse (pp)

| Forward | Level | Common eligibility | Teacher gap change | Student gap change |
| --- | --- | --- | --- | --- |
| noise → jpeg | 1 | True | -0.65 [-2.20, 0.85] | -0.93 [-1.83, 0.02] |
| noise → jpeg | 2 | True | -4.10 [-6.30, -2.00] | -0.77 [-1.98, 0.47] |
| noise → jpeg | 3 | True | -4.95 [-7.65, -2.45] | -5.27 [-6.77, -3.75] |
| blur → pixelation | 1 | False | 1.95 [0.25, 3.65] | 1.17 [0.22, 2.15] |
| blur → pixelation | 2 | True | 2.70 [0.05, 5.40] | 3.30 [1.85, 4.75] |
| blur → pixelation | 3 | True | -0.55 [-3.05, 2.30] | 3.15 [1.40, 4.77] |

## Changes relative to CE

| Family | Student | Observations | Benefit (%) | Harm (%) | Net (pp) |
| --- | --- | --- | --- | --- | --- |
| clean | S_A | 6000 | 7.45 | 4.37 | 3.08 |
| clean | S_AR | 6000 | 7.07 | 4.72 | 2.35 |
| single | S_A | 72000 | 7.35 | 11.22 | -3.87 |
| single | S_AR | 72000 | 7.50 | 9.35 | -1.84 |
| chain | S_A | 72000 | 7.47 | 13.38 | -5.91 |
| chain | S_AR | 72000 | 8.08 | 10.50 | -2.42 |

## Calibration and confidence

| Family | Model | NLL | ECE | Mean confidence | Error and high (%) | Error given high (%) |
| --- | --- | --- | --- | --- | --- | --- |
| clean | S0 | 0.5659 | 0.0694 | 0.8926 | 4.3333 | 6.1451 |
| clean | S_A | 0.5543 | 0.0847 | 0.9397 | 6.0667 | 7.3078 |
| clean | S_AR | 0.5839 | 0.0894 | 0.9338 | 6.0667 | 7.5036 |
| clean | T_A | 0.4163 | 0.0599 | 0.9482 | 4.2000 | 4.9470 |
| clean | T_AR | 0.4143 | 0.0590 | 0.9373 | 3.9000 | 4.7016 |
| single | S0 | 0.7809 | 0.0922 | 0.8480 | 4.5528 | 7.6637 |
| single | S_A | 1.0076 | 0.1408 | 0.8592 | 7.3444 | 11.7277 |
| single | S_AR | 0.9526 | 0.1290 | 0.8673 | 7.4403 | 11.4020 |
| single | T_A | 1.4250 | 0.2039 | 0.8845 | 11.9917 | 17.6391 |
| single | T_AR | 1.1211 | 0.1578 | 0.8825 | 9.1750 | 13.4572 |
| chain | S0 | 0.9893 | 0.1197 | 0.8148 | 5.3569 | 10.3214 |
| chain | S_A | 1.3229 | 0.1830 | 0.8191 | 8.6375 | 16.1696 |
| chain | S_AR | 1.1909 | 0.1627 | 0.8337 | 8.3667 | 14.5800 |
| chain | T_A | 1.8259 | 0.2644 | 0.8513 | 14.6722 | 24.5292 |
| chain | T_AR | 1.3434 | 0.1902 | 0.8531 | 10.1708 | 16.6678 |

High confidence requires probability ≥ 0.90. ECE averages 15-bin estimates across conditions and seeds. Conditional percentages use pooled counts. Observations reuse images.
