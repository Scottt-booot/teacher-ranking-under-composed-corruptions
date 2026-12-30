# Supplementary Analysis

This post-report analysis uses the [archived decisions](../results/decisions.npz) at the same nine selected checkpoints. It extends the [original report](../paper/report.pdf) with paired changes in the benefit of distillation and a second image set for the decision decomposition. No models were retrained.

## Does the gain on clean images persist?

Let G be the accuracy of the AugMix + RLAT student (AR) minus the matched label-only student (CE), in percentage points. Change is G on ordered pairs minus G on clean images. Its interval is computed from the paired change within each bootstrap draw.

| Image set | Clean G | Ordered G | Change | AR minus A on pairs |
|---|---:|---:|---:|---:|
| CIFAR-10.1 | +2.35 [1.45, 3.23] | −2.42 [−2.95, −1.87] | **−4.77 [−5.63, −3.85]** | +3.49 [3.01, 3.99] |
| CIFAR-10 test | +1.05 [0.74, 1.36] | −2.92 [−3.14, −2.70] | **−3.97 [−4.27, −3.67]** | +3.29 [3.09, 3.46] |

## Which decisions differ?

A is the AugMix student. On each ordered observation compute AR correctness minus A correctness. Sum this signed difference separately where CE was right (net errors avoided) and where CE was wrong (net additional corrections). Their sum is the total net advantage. Divide the first sum by the total to obtain the share. This accounting identity does not identify a causal mechanism.

| Image set | Observations per student | Fewer errors | Extra corrections | Net | Fewer errors / net, 95% interval |
|---|---:|---:|---:|---:|---:|
| CIFAR-10.1 | 72,000 | 2,072 | 443 | 2,515 | **82.4% [76.4%, 88.7%]** |
| CIFAR-10 test | 360,000 | 10,450 | 1,396 | 11,846 | **88.2% [85.7%, 90.9%]** |

## Sampling and interpretation

For each dataset separately, draw the original image IDs with replacement 2,000 times, keeping all models, seeds and conditions for an image together. There are 2,000 and 10,000 images respectively. A single NumPy default_rng stream seeded with 20261130 processes CIFAR-10.1 first and CIFAR-10 test second. Each draw recomputes the ratio from pooled counts. No draw had a zero denominator.

Intervals are pointwise 2.5th and 97.5th percentiles conditional on trained weights. They capture image variation under the chosen corruption generator. They do not include retraining uncertainty or adjust for multiple comparisons. The two image sets are not paired with each other. See [limitations](../docs/limitations.md).

## Reproduce from repository root

~~~sh
python -m pip install -r requirements-analysis.txt
python scripts/supplement.py --check
python scripts/supplement_figures.py
~~~

The [analysis](../scripts/supplement.py) writes to build/supplementary and checks the [reference estimates](estimates.csv) to six decimal places. The [plot script](../scripts/supplement_figures.py) rebuilds the [comparison](findings.svg) and [design diagram](design.svg). The original report, results and plots are unchanged.
