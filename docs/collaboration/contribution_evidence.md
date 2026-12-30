# Contributor evidence

The [development index](development_records.csv) connects each short identifier below to a Git author date, account, full source revision and related public path. Primary responsibilities can overlap. In particular, model implementation, pipeline integration and statistical analysis involved multiple contributors.

### [Yunfan Cui](https://github.com/fan-1-cui)

- Trained the six students at seeds 2026 and 4220 and recorded evaluation and selection evidence (082fe54, 1e73e80, 5c17427). [Training histories](../../results/training)
- Checked continuity after the resumed run (cd7d709). Delivered supplementary predictions and the nine-checkpoint mapping (d4d34f8). [Matched inputs](../../results/cross_dataset/inputs.csv)

### [Shangwen Pei](https://github.com/Scottt-booot)

- Coordinated the research plan and integrated the shared student training pipeline, including paired views and deterministic corruption generation (c390b7b, 1e280d3, 918c14e). [View generator](../../src/experiment/dda_corruptions.py)
- Developed [cross-seed inference and tests](../../src/statistics) (74a678f) and aggregated paired results (1abaa09, 3b57cec).
- Decomposed [student errors](../../results/primary/events.csv), analyzed calibration and prepared figures (e6ea90f). Integrated the [two image sets](../../results/cross_dataset/cross_dataset.csv) at matched weights (cc71e2e).
- Maintains the public release, [post-report analysis](../../supplementary/README.md) and [reproduction workflow](../../.github/workflows/verify.yml). These contributions followed the original study.

### [Hengyi Xiang](https://github.com/hengyixiang1506-star)

- Independently checked pilot and formal training records, the repaired archive and seed-42 order effects (e8d0f76, b0e4718, 07dd3e1, 34c96b7).
- Reconstructed ordered-pair event counts (1773737) and audited one selected cross-dataset contrast (e50d6ad). [Verification scope](verification_history.md)

### [Hengrui Zhang](https://github.com/Hengrui-bot)

- Contributed the [student architecture](../../src/experiment/dda_student.py), trained the three seed-42 students and delivered [25-condition evaluation](../../src/experiment/dda_eval.py) (ac5795e). Implemented early analysis and refined the ranking tie rule (ed4d35a, eda4e22).
- Archived selected weights and checked scores, loss components and trajectories across all nine runs (5643a7d, 16f65c3, 9aec1e9). [Selection records](../../results/training/runs.csv)
