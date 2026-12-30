# How changes reached the research release

These numbers refer to the private project. Status is a snapshot of the original development records. The linked destinations are publicly accessible.

| PR | Opened by | Source tip | State | Integration evidence |
|---|---|---|---|---|
| 1 | Hengyi Xiang | e8d0f76 | Open | All 13 pilot files had matching Git blobs in the tree at 2cfeaeb on main. [Pilot checks](verification_history.md) |
| 2 | Hengyi Xiang | b0e4718 | Open | All 11 formal verification files had matching blobs at b694fb1 on main. Paths could differ. [Training checks](verification_history.md) |
| 3 | Shangwen Pei | 9d65b0f | Open | 74a678f delivered the [cross-seed tools](../../src/statistics). The main analysis recorded 9d65b0f as its pinned analysis snapshot. The latter commit updated a log outside the project path. |
| 5 | Shangwen Pei | e6ea90f | Merged | Merged by Shangwen Pei as fcfbd55 on Dec 14. [Decision and calibration results](../../results/primary) |
| 6 | Shangwen Pei | cc71e2e | Open | The report and release used the [matched analysis](../../results/cross_dataset/cross_dataset.csv) from this branch. A separate check reached main in e50d6ad. |

Issue 4 tracked the seed-42 handoff, independent verification and closure. Hengrui Zhang opened it and Hengyi Xiang reported the check. None of the five PRs had formal GitHub review submissions at inspection. Independent experiment checks are documented separately from code approvals.
