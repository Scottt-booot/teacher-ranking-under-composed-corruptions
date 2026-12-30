"""Paired post-report estimates from the archived correctness arrays."""
import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "build/supplementary"
SEED = 20261130
DRAWS = 2000


def analyze(dataset, records, names, rng):
    clean = names.index("clean")
    pairs = [i for i, name in enumerate(names) if "_then_" in name]
    if len(pairs) != 12 or records.shape[:3] != (3, 3, 25):
        raise ValueError("Expected three seeds, three students and 12 ordered pairs")
    ce, a, ar = records.astype(np.int8).transpose(1, 0, 2, 3)
    gain = ar - ce
    gap = ar - a
    # On CE successes the difference counts avoided harms. On CE failures
    # it counts additional corrections. Both are signed net differences.
    harms = ce * gap
    fixes = (1 - ce) * gap
    np.testing.assert_array_equal(harms + fixes, gap)
    clean_gain = gain[:, clean].mean(axis=0)
    pair_gain = gain[:, pairs].mean(axis=(0, 1))
    net = gap[:, pairs].sum(axis=(0, 1))
    avoided = harms[:, pairs].sum(axis=(0, 1))
    unit = np.column_stack((clean_gain, pair_gain, pair_gain - clean_gain,
                            net / 36, avoided / 36))

    def measures(x):
        if np.any(x[..., 3] == 0):
            raise ValueError("Undefined contribution for zero student gap")
        return 100 * np.stack((x[..., 0], x[..., 1], x[..., 2], x[..., 3],
                               x[..., 4] / x[..., 3]), axis=-1)

    # All views, students and seeds of one image receive the same weight.
    n = len(unit)
    samples = np.concatenate([
        unit[rng.integers(n, size=(50, n))].mean(axis=1)
        for _ in range(DRAWS // 50)
    ])
    point = measures(unit.mean(axis=0))
    lo, hi = np.percentile(measures(samples), [2.5, 97.5], axis=0)
    row = dict(dataset=dataset, images=n, avoided=int(avoided.sum()),
               corrections=int(fixes[:, pairs].sum()), net=int(net.sum()))
    for i, metric in enumerate(("clean_pp", "ordered_pp", "change_pp",
                                "ar_minus_a_pp", "avoided_pct")):
        for suffix, values in [("", point), ("_lo", lo), ("_hi", hi)]:
            row[metric + suffix] = round(float(values[i]), 6)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    rows = []
    with np.load(ROOT / "results/decisions.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["models"][:3], ["S0", "S_A", "S_AR"])
        np.testing.assert_array_equal(z["seeds"], [42, 2026, 4220])
        for label, key in [("CIFAR-10.1", "primary_correct"), ("CIFAR-10 test", "test_correct")]:
            rows.append(analyze(label, z[key][:, :3], list(z["conditions"]), rng))
    DEST.mkdir(parents=True, exist_ok=True)
    output = DEST / "estimates.csv"
    with output.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(output.read_text())
    if args.check:
        reference = ROOT / "supplementary/estimates.csv"
        if reference.read_bytes() != output.read_bytes():
            raise ValueError("Supplementary results differ from the published estimates")


if __name__ == "__main__":
    main()
