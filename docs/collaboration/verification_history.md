# Independent verification history

Hengyi Xiang reconstructed selected quantities from experiment records supplied by the training and analysis contributors. The scope varied by check.

| Evidence | What was checked | Public counterpart |
|---|---|---|
| e8d0f76 and 2cfeaeb | Pilot checkpoint selection and evaluation metrics | [Selection protocol](../experimental_design.md) |
| b0e4718, 07dd3e1 and a0657d2 | Formal seed-42 logs, repaired archive and selected validation scores | [Run summary](../../results/training/runs.csv) |
| 34c96b7 | Recalculation of seed-42 order contrasts | [Order effects](../../results/primary/order_effects.csv) |
| de1dab3 | Primary evidence review and pilot provenance correction | [Limits of the historical evidence](../limitations.md) |
| 1773737 | Reconstructed ordered-pair decisions, including 2,072 fewer errors and 443 more corrections for AR than A | [Event counts](../../results/primary/events.csv) |
| e50d6ad | One matched condition on CIFAR-10 test at seed 42 | [Independent check receipt](../../results/verification/spotcheck.json) |

## Interpreting the final check

For level-2 noise followed by JPEG, CE, A and AR classified 8,559, 8,466 and 8,577 of 10,000 images correctly. AR beat CE by 0.18 percentage points on this condition despite trailing on average across ordered pairs. The check covered prediction records and checkpoint mappings for this condition. It did not rehash all nine weight files or repeat training.

## Recheck using the public evidence

Run python scripts/verify_results.py from the repository root to check the compact decision arrays, the three selected counts, checkpoint records and main contrasts. Full historical logs, logits and unpublished intermediate states are outside this release.
