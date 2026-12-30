# Contributions

| Contributor | Responsibilities and evidence |
|---|---|
| [Yunfan Cui](https://github.com/fan-1-cui) | Trained six students across two seeds, checked training continuity and delivered [matched test predictions and checkpoint mappings](../results/cross_dataset/inputs.csv). |
| [Shangwen Pei](https://github.com/Scottt-booot) | Coordinated the study, integrated the [shared training pipeline](../src/experiment), developed [cross-seed statistics](../src/statistics), decomposed errors and integrated both datasets. Maintains the public release and [supplementary analysis](../supplementary/README.md). |
| [Hengyi Xiang](https://github.com/hengyixiang1506-star) | Independently checked training and evaluation records, reconstructed ordered decision counts and [audited a test contrast](../results/verification/spotcheck.json). |
| [Hengrui Zhang](https://github.com/Hengrui-bot) | Contributed the student architecture and early analysis, trained seed 42, implemented [evaluation](../src/experiment/dda_eval.py) and audited [nine training histories](../results/training). |

[Evidence by contributor](../docs/collaboration/contribution_evidence.md) · [File provenance](../docs/collaboration/artifact_provenance.csv)

The analysis uses [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), [CIFAR-10.1 v6](https://github.com/modestyachts/CIFAR-10.1), [RobustBench](https://github.com/RobustBench/robustbench), [pre-activation residual networks](https://arxiv.org/abs/1603.05027), [AugMix](https://arxiv.org/abs/1912.02781), [RLAT](https://proceedings.mlr.press/v180/kireev22a.html), [output distillation](https://arxiv.org/abs/1503.02531) and [calibration analysis](https://proceedings.mlr.press/v70/guo17a.html).
