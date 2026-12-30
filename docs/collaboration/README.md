# Collaboration archive

Four contributors developed the study in a private course repository. This public release collects the resulting code and evidence. Its Git history starts with the consolidated release. The original repository also contains unrelated coursework and internal material, so its history remains private.

[Research timeline](research_timeline.md) · [Contributor evidence](contribution_evidence.md) · [Pull requests](pull_requests.md) · [Independent checks](verification_history.md)

## How to read the records

The [development index](development_records.csv) selects 32 milestones from 94 unique non-merge commits affecting final_project/ across eight team branch tips. Of those 94, 89 were reachable from main. The count excludes commits confined to plans and logs. It includes separate uploads of equivalent files. Commits measure repository activity, not effort. The project window runs from 13 October to 15 December 2026.

We grouped author aliases by their GitHub account associations. The dates are Git author dates. Summaries describe the relevant contribution in English. The main and branch labels describe commit reachability in the original snapshot. Related public paths point to evidence or downstream work and do not imply sole authorship. The separate [PR record](pull_requests.md) explains how branch work was used.

## Verify the public files

From the repository root with NumPy installed, run the following command.

~~~sh
python scripts/verify_provenance.py
~~~

The [artifact inventory](artifact_provenance.csv) covers 38 research CSVs. It excludes the two archive indexes and generated build outputs. SHA-256 values refer to file bytes. A source revision identifies the snapshot used for comparison, which can be later than the original file creation.

| Transformation | Count | What was checked |
|---|---:|---|
| identical | 35 | Each public CSV matched a private Git blob byte for byte at main or the matched-evaluation snapshot. The public check compares the file with both recorded digests. |
| redacted | 1 | All nine training rows matched the original after removing host, run ID and metrics path fields. The public check verifies the released digest, row count and excluded fields. |
| projection | 1 | The checkpoint manifest selects seed, student group, best epoch and SHA-256 from the public training table. The check repeats that projection. |
| recomputed | 1 | The supplementary table comes from results/decisions.npz. The check reruns the paired analysis and compares its output. |

The public check verifies file integrity and internal consistency. Original author attribution, private commit membership, PR status and private source comparisons are maintainer-recorded findings. Independent inspection of those originals requires access to the team repository. No private access token is needed for public checks.
