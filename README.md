# Does Teacher Ranking Survive Distillation under Composed Image Corruptions?

Yunfan Cui · Shangwen Pei · Hengyi Xiang · Hengrui Zhang

[Research report (PDF)](paper/report.pdf) · [Results](results/tables/a2.md) · [Reproduction guide](docs/reproduction.md) · [Author contributions](docs/contributions.md)

A camera can record a noisy image and compress it before transmission. If we choose a teacher that handles those two operations well, will its student inherit that advantage? We tested two frozen PreActResNet-18 teachers on 25 conditions using three paired seeds and nine ResNet-20 training runs.

## Findings

The AugMix + RLAT teacher produced the stronger distilled student on average under ordered corruptions. **Training on labels alone still gave the best average accuracy on those inputs.**

- **CE** learns from labels with the same augmented views as the distilled students.
- **A** and **AR** also learn from an AugMix teacher and an AugMix + RLAT teacher, respectively.

| Ordered pairs | CE accuracy | A accuracy | AR accuracy | AR minus A | AR minus CE |
|---|---:|---:|---:|---:|---:|
| CIFAR-10.1 v6 | 69.61% | 63.70% | 67.19% | +3.49 pp | −2.42 pp |
| CIFAR-10 test | 82.07% | 75.87% | 79.16% | +3.29 pp | −2.92 pp |

Differences are in percentage points (pp), computed before rounding. The two evaluations use identical student weights. On clean CIFAR-10.1 images, both distilled students outperformed CE.

On CIFAR-10.1, students preserved the teacher ranking in **11 of 12** eligible ordered conditions. All eligible teacher gaps favored AR. The AR student introduced 2,072 fewer errors on examples CE got right, accounting for **82.4%** of its 2,515 additional correct decisions over A.

![Performance relative to the matched CE baseline](figures/4_baseline.png)

[Ranking by condition](figures/1_gaps.png) · [Order effects](figures/2_order.png) · [Decision decomposition](figures/3_events.png) · [Cross-dataset comparison](figures/6_cross_dataset.png)

## Offline checks

From the repository root, in a Python 3.12+ environment with NumPy installed, run

~~~sh
python scripts/verify_results.py
~~~

The check reads SHA256SUMS, verifies nine selections and the checkpoint mapping, reconstructs 450 student accuracy counts and 12 paired image intervals, and checks ranking, events, calibration and the independent test condition. No network, GPU or model loading is needed. It checks the distributed files byte for byte. Keep edits separate from the reference copy.

For tables and plots, install the analysis dependencies if needed.

~~~sh
python -m pip install -r requirements-analysis.txt
python scripts/rebuild.py
python -m unittest discover -s src/statistics
~~~

Rebuilt results go to build/. Compare build/tables/paper_tables.md and build/tables/a2.md with the CSVs. The script compares nine regenerated tables with the distributed records. See [reproduction](docs/reproduction.md), [results index](docs/results_guide.md) and [contributions](docs/contributions.md).


## What is included

- **src/experiment** contains training, data, models and inference. **src/statistics** contains the original statistical routines and tests.
- **results** contains image-level correctness, primary confidence, intermediate counts, training curves and matched summaries. **figures** contains the existing research plots in PDF, PNG and SVG.
- [Experimental design](docs/experimental_design.md) · [Scope and limitations](docs/limitations.md) · [Checkpoint records](checkpoints/README.md)

## Licensing

Copyright © 2026 Yunfan Cui, Shangwen Pei, Hengyi Xiang and Hengrui Zhang. Each license applies to the materials listed below.

| Original project materials | License |
|---|---|
| Software in src/ and scripts/, including tests, code comments, dependency specifications and configuration files | [MIT](LICENSE) |
| Report, figures, README, docs/, citation metadata and checkpoint documentation | [CC BY 4.0](LICENSE-CC-BY-4.0) |
| All team-generated experimental data and compilations in results/ and checkpoints/, including derived per-image measurements, training records, tables and manifests | [CC BY 4.0](LICENSE-CC-BY-4.0) |

The grant covers rights held by the authors. Third-party software, datasets, pretrained weights, fonts and other external materials retain their own terms. See [third-party notices](THIRD_PARTY_NOTICES.md). The repository contains no dataset images or model weights.

## Attribution and citation

For software redistribution, retain the copyright and permission notice in [LICENSE](LICENSE). For [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) materials, credit the authors, link to the source and license, retain applicable notices and indicate any changes. Suggested credit follows.

> Yunfan Cui, Shangwen Pei, Hengyi Xiang and Hengrui Zhang (2026). [Does Teacher Ranking Survive Distillation under Composed Image Corruptions?](https://github.com/Scottt-booot/teacher-ranking-under-composed-corruptions) [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

For academic citations, use [CITATION.cff](CITATION.cff).
