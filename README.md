# Does Teacher Ranking Survive Distillation under Composed Image Corruptions?

Yunfan Cui · Shangwen Pei · Hengyi Xiang · Hengrui Zhang

[![Reproduction](https://github.com/Scottt-booot/teacher-ranking-under-composed-corruptions/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/Scottt-booot/teacher-ranking-under-composed-corruptions/actions/workflows/verify.yml)
[![Python](https://img.shields.io/badge/Python-3.12%2B-35648a)](requirements-analysis.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-training-b74222)](src/experiment)
[![Code](https://img.shields.io/badge/Code-MIT-006f63)](LICENSE)
[![Research](https://img.shields.io/badge/Research-CC%20BY%204.0-365ca1)](LICENSE-CC-BY-4.0)

[Research report (PDF)](paper/report.pdf) · [Supplementary Analysis](supplementary/README.md) · [Results](results/tables/a2.md) · [Quick start](#quick-start) · [Contributions](#author-contributions)

**Both distilled students beat label-only training on clean images. Under ordered corruptions, the label-only student had the highest average accuracy on both image sets.**

We trained three ResNet-20 students per seed using identical image views. **CE** used labels alone. **A** and **AR** also learned from frozen PreActResNet-18 teachers trained with AugMix and AugMix + RLAT, respectively.

## Key findings

- **The gain reversed.** On CIFAR-10.1, AR went from 2.35 percentage points ahead of CE on clean images to 2.42 points behind on ordered pairs. The change was **−4.77 pp** on CIFAR-10.1 and **−3.97 pp** on CIFAR-10 test.
- **AR retained more of CE’s correct decisions.** On ordered pairs, fewer new errors accounted for **82.4%** and **88.2%** of AR’s net advantage over A across the two image sets.

![Top panel shows AR minus CE changing sign on both datasets. Bottom panel decomposes AR minus A into fewer errors and additional corrections.](supplementary/findings.png)

The [post-report analysis](supplementary/README.md) adds the paired changes and extends the decision breakdown to CIFAR-10 test. Intervals use 2,000 image-level bootstrap draws at fixed weights. The original [technical report](paper/report.pdf) is unchanged.

## Experimental design

![Three matched training branches per seed, followed by fixed-checkpoint evaluation on two image sets.](supplementary/design.png)

Each student saw clean and singly corrupted training views. We selected checkpoints on validation images using those same families, then tested both orders of noise with JPEG and motion blur with pixelation. The 25 conditions comprise one clean, 12 single and 12 ordered conditions. [Training protocol](docs/experimental_design.md) · [Selection records](results/training/runs.csv)

## Results across image sets

| Image set | Input | CE | A | AR | AR − CE |
|---|---|---:|---:|---:|---:|
| CIFAR-10.1 | Clean | 82.45% | **85.53%** | 84.80% | +2.35 pp |
| CIFAR-10.1 | Ordered | **69.61%** | 63.70% | 67.19% | −2.42 pp |
| CIFAR-10 test | Clean | 91.61% | **92.92%** | 92.66% | +1.05 pp |
| CIFAR-10 test | Ordered | **82.07%** | 75.87% | 79.16% | −2.92 pp |

The same nine checkpoints were evaluated on both image sets. Differences use unrounded accuracies. [All families and between-run standard deviations](results/tables/a2.md)

### Which decisions explain the gap?

On CIFAR-10.1 ordered pairs, AR made **2,515 more correct decisions** than A. It corrected 443 more CE mistakes and introduced 2,072 fewer errors where CE was right. On CIFAR-10 test the corresponding counts were 1,396 and 10,450. [Counts and intervals](supplementary/estimates.csv)

### Ranking and order

Students retained the teacher ranking in **11 of 12** eligible ordered conditions on CIFAR-10.1. All eligible teacher gaps favored AR. Across 24 corruption conditions the teacher and student gaps had Spearman ρ = 0.860.

At the highest noise and JPEG level, AR led A by **3.22 pp** with noise first and **8.48 pp** with compression first. The margin changed by **5.27 pp** before rounding. This exploratory contrast describes the relative gap between models.

![Forward minus reverse order for teachers and students, with paired image intervals](figures/2_order.png)

<details>
<summary>More research plots and data</summary>

[Teacher and student gaps](figures/1_gaps.png) · [Decision counts](figures/3_events.png) · [CE baseline](figures/4_baseline.png) · [Calibration](figures/5_calibration.png) · [Matched evaluation](figures/6_cross_dataset.png) · [Data dictionary](docs/results_guide.md)

</details>

## Quick start

From the repository root with Python 3.12+ and NumPy, verify the main findings and the supplementary estimates on CPU. Both commands run offline without weights or dataset downloads.

~~~sh
python scripts/verify_results.py
python scripts/supplement.py --check
~~~

To rebuild the tables and plots and run the statistical tests in a fresh environment:

~~~sh
python -m pip install -r requirements-analysis.txt
python scripts/rebuild.py
python scripts/supplement.py --check
python scripts/supplement_figures.py
python -m unittest discover -s src/statistics
~~~

Outputs go to build/. The verification script checks the byte integrity of the distributed files, nine checkpoint selections, 450 student accuracy counts and 12 paired intervals. Use a clean checkout. [Training and inference instructions](docs/reproduction.md) · [CI workflow](.github/workflows/verify.yml)

## Repository guide

| Path | Contents |
|---|---|
| [src/experiment](src/experiment) · [src/statistics](src/statistics) | PyTorch training, evaluation, paired inference and tests |
| [scripts](scripts) · [supplementary](supplementary) | Reconstruction tools and post-report analyses |
| [results](results) · [figures](figures) | Compact decision arrays, archived tables, curves and plots |
| [checkpoints](checkpoints) · [docs](docs) | Weight hashes, methods, provenance and interpretation |

## Author contributions

| Contributor | Work |
|---|---|
| Yunfan Cui | Trained and evaluated seeds 2026 and 4220, completed supplementary evaluation and checked [prediction records](results/cross_dataset). |
| **Shangwen Pei** | Coordinated the study, aggregated [paired estimates](results/primary/family.csv), decomposed [student errors](results/primary/events.csv), integrated cross-dataset results and packaged the [reproduction tools](scripts). |
| Hengyi Xiang | Independently reviewed experimental evidence, reconstructed decision counts and audited a [matched test condition](results/verification/spotcheck.json). |
| Hengrui Zhang | Trained seed 42, archived weights and checked [selection scores and trajectories](results/training) for all nine runs. |

## Scope and limitations

The study compares two teachers with one student architecture and one training budget. Both image sets use the same synthetic generator. The error decomposition is descriptive, and the comparison cannot isolate RLAT’s causal effect. The image intervals do not include retraining variability. [Evidence limits](docs/limitations.md) · [Contributions and sources](docs/contributions.md)

## Licensing

Copyright © 2026 Yunfan Cui, Shangwen Pei, Hengyi Xiang and Hengrui Zhang. Each license applies to the materials listed below.

| Original project materials | License |
|---|---|
| Software in src/, scripts/ and .github/workflows/, including tests, code comments, dependency specifications and configuration files | [MIT](LICENSE) |
| Report, figures, supplementary/ materials, README, docs/, citation metadata and checkpoint documentation | [CC BY 4.0](LICENSE-CC-BY-4.0) |
| All team-generated experimental data and compilations in results/ and checkpoints/, including derived per-image measurements, training records, tables and manifests | [CC BY 4.0](LICENSE-CC-BY-4.0) |

The grant covers rights held by the authors. Third-party software, datasets, pretrained weights, fonts and other external materials retain their own terms. See [third-party notices](THIRD_PARTY_NOTICES.md). The repository contains no dataset images or model weights.

## Attribution and citation

For software redistribution, retain the copyright and permission notice in [LICENSE](LICENSE). For [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) materials, credit the authors, link to the source and license, retain applicable notices and indicate any changes. Suggested credit follows.

> Yunfan Cui, Shangwen Pei, Hengyi Xiang and Hengrui Zhang (2026). [Does Teacher Ranking Survive Distillation under Composed Image Corruptions?](https://github.com/Scottt-booot/teacher-ranking-under-composed-corruptions) [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

For academic citations, use [CITATION.cff](CITATION.cff).
