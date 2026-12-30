# From decisions to results

All paths below are relative to results/. Select variant=primary where applicable. Primary is CIFAR-10.1 v6. The matched second set is CIFAR-10 test.

| Question | Source | Interpretation |
|---|---|---|
| Which weights? | training/runs.csv, training/curves_data.csv, cross_dataset/inputs.csv | Epoch scores, identifiers and SHA-256. Paths in inputs.csv identify upstream archives. |
| Ranking | primary/conditions.csv, primary/rpr.csv | Require abs(teacher difference) ≥ 0.5 pp. Match signs after averaging students over seeds. Ties stay in the denominator. Single 9/11, ordered 11/12. |
| Accuracy | primary/family.csv, primary/per_seed_accuracy.csv | delta_t and delta_s use AR minus A. g_a and g_ar subtract CE. Image intervals condition on fixed weights. |
| Association | primary/correlation.csv | both, omitted=none gives Pearson 0.763 and Spearman 0.860 across 24 conditions. |
| Order | primary/order_effects.csv, primary/rq2_blocks.csv | Forward gap minus reverse gap. At severe noise/JPEG, gaps are 3.22 and 8.48 pp. |
| Decisions | primary/events.csv | chain, seed=all, stratum=all. A corrected 5,378 and introduced 9,634 errors. AR corrected 5,821 and introduced 7,562. Net gain = 443 + 2,072. |
| Calibration | primary/calibration.csv | ECE averages 15-bin estimates per condition and seed. Conditional high-confidence errors divide by high-confidence predictions, joint errors divide by all predictions. Threshold 0.90. |
| Transfer | cross_dataset/a2_cells.csv and cross_dataset/cross_dataset.csv | 150 dataset × seed × condition rows, each with three students. sample_sd describes three within-run differences. |

## Compact records

Read decisions.npz with numpy.load(..., allow_pickle=False). Axes are seed, model, condition, original image ID. Read seeds, models and conditions for ordering. primary_correct and confidence have shape (3,5,25,2000). test_correct has shape (3,3,25,10000) for the first three models. disagree has shape (3,25,2000) and compares T_A with the seed-42 T_AR reference. Confidence is the maximum softmax probability derived from the original logits. Teacher seed slots record evaluations, not independent training. Use T_AR slot zero throughout for primary and slot one for sensitivity.

The compact records omit class labels, raw logits and images. Class-level event tables and distributional summaries such as NLL reuse archived intermediate CSVs in inputs/. They cannot be independently reconstructed from correctness alone. scripts/analyze.py consumes both variants of the intermediate tables. scripts/a2.py reads selected epoch hashes and counts. scripts/verify_results.py independently checks the principal statistics with 2,000 shared image draws using seed 20261130.
