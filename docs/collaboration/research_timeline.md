# Research timeline

The dates below follow recorded deliveries. Individual training runs may have occurred earlier. The [development index](development_records.csv) gives full private revision identifiers for selected milestones.

| Phase | Period in 2026 | Decision and evidence |
|---|---|---|
| 1 · Design | Oct 13–17 | The team framed two comparisons, between teachers and against a matched label-only student. Proposal and reference work includes c390b7b and 1e280d3. [Study design](../experimental_design.md) |
| 2 · Implementation | Nov 14–17 | Shared image views and a common evaluation protocol made paired comparisons possible. See 918c14e, ac5795e and eda4e22 for integration, 25-condition inference and the tie rule. [Experiment code](../../src/experiment) |
| 3 · Training | Nov 17–18 | The team recorded training and evaluation evidence for three seeds and independently checked early runs. See 082fe54, 1e73e80 and b694fb1. [Training curves](../../results/training/curves_data.csv) |
| 4 · Statistical tools | Nov 30–Dec 10 | Cross-seed tests and shared image resampling arrived in 74a678f. Checks of the repaired archive and selected epochs followed in 07dd3e1 and a0657d2. [Statistical routines](../../src/statistics) |
| 5 · Primary analysis | Dec 11–12 | The team tracked resumed training and three differences in teacher predictions. The analysis compared two complete teacher reference sets. See 5c17427, cd7d709, 1abaa09 and de1dab3. [Sensitivity results](../../results/primary/sensitivity.csv) |
| 6 · Matched evaluation | Dec 14–15 | d4d34f8 delivered predictions, 9aec1e9 documented training, cc71e2e aligned the image sets and e50d6ad checked one condition independently. [Matched results](../../results/tables/a2.md) |
| 7 · Public release | Dec 30 | Shangwen Pei consolidated the [report and code](https://github.com/Scottt-booot/teacher-ranking-under-composed-corruptions/commit/ca68e2a), documented [licensing](https://github.com/Scottt-booot/teacher-ranking-under-composed-corruptions/commit/92c3f1d) and added [supplementary analysis and CI](https://github.com/Scottt-booot/teacher-ranking-under-composed-corruptions/commit/e636cb0). |

Phase 7 belongs to the public repository and is excluded from the original 94 commits.
