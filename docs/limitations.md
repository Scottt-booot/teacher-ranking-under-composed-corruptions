# Interpretation and evidence limits

All eligible teacher gaps favor AR, so always predicting AR would match the observed ranking preservation rate. The comparison does not isolate the causal effect of RLAT. Both image sets share the same synthetic generator. Images differ between datasets and no image-level pairing is made across datasets.

Training environment differed for seed 42. Seed 4220 AR resumed after epoch 71 and the intermediate optimizer state is unavailable. Some view fingerprints were reconstructed. Two AR teacher evaluations differ on three decisions. Primary uses the entire seed-42 teacher reference. Sensitivity uses the entire seed-2026 reference. Overall event counts and RPR were stable, but some teacher-dependent strata changed. A previous unmatched CIFAR-10-C comparison is excluded.

The independent spot check covered only CIFAR-10 test, seed 42, noise_then_jpeg_l2. Correct counts were 8559, 8466 and 8577 for CE, A and AR out of 10,000 each. It checked the mapping, not all nine weight binaries. Equal student updates exclude teacher inference cost.
