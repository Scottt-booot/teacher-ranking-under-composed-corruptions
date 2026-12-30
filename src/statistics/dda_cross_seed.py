"""Validate and summarize predictions on a CPU."""

import argparse
import csv
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dda_eval_inputs import (CHAINS, LEVELS, MODELS, PAIRS, SEEDS, SINGLES,
                             load_evaluation, sha256_file)
from dda_rq3 import rq3


CONTRASTS = ("delta_s", "g_a", "g_ar")
BOOTSTRAP_SEED = 20261130
N_RESAMPLES = 2000
ELIGIBILITY_PP = 0.5
ELIGIBILITY_COUNT_FACTOR = int(100 / ELIGIBILITY_PP)


def correct_predictions(evaluation):
    return np.stack([np.stack([evaluation.predictions[seed][model] == evaluation.labels
                              for model in MODELS]) for seed in SEEDS])


def seed_accuracy(correct, conditions):
    table = []
    for seed, results in zip(SEEDS, correct.mean(axis=-1)):
        for index, condition in enumerate(conditions):
            ta, tar, s0, sa, sar = results[:, index] * 100
            row = dict(zip(MODELS, (ta, tar, s0, sa, sar)))
            table.append({"seed": seed, "condition": condition, **row, "delta_t": tar - ta,
                          "delta_s": sar - sa, "g_a": sa - s0, "g_ar": sar - s0})
    return table


def family_accuracy(correct, conditions):
    rows = []
    families = {"clean": ("clean",), "single": SINGLES, "chain": CHAINS}
    if len(conditions) != 25:
        families = {"cifar10_c": conditions}
    rates = correct.mean(axis=-1) * 100
    for family, names in families.items():
        selected = rates[:, :, [conditions.index(name) for name in names]]
        for model_index, model in enumerate(MODELS):
            means = selected[:, model_index].mean(axis=-1)
            minima = selected[:, model_index].min(axis=-1)
            rows.append({"family": family, "model": model, "n_conditions": len(names),
                         **{f"mean_{seed}": value for seed, value in zip(SEEDS, means)},
                         **{f"minimum_{seed}": value for seed, value in zip(SEEDS, minima)},
                         "mean_pp": means.mean(), "sample_sd_pp": means.std(ddof=1)})
    return rows


def joint_counts(correct, n_resamples=N_RESAMPLES, rng_seed=BOOTSTRAP_SEED):
    """A single original-image draw weights all conditions, models and seeds."""
    values = correct.astype(np.int8)
    teacher = values[0, 1] - values[0, 0]
    students = np.stack((values[:, 4] - values[:, 3], values[:, 3] - values[:, 2],
                         values[:, 4] - values[:, 2]), axis=1)
    series = np.concatenate((teacher[None], students.reshape(-1, *teacher.shape)))
    n_images = series.shape[-1]
    flat = series.reshape(-1, n_images).T.astype(np.float64)
    rng = np.random.default_rng(rng_seed)
    draws = np.empty((n_resamples, *series.shape[:2]), dtype=np.int64)
    for start in range(0, n_resamples, 100):
        count = min(100, n_resamples - start)
        ids = rng.integers(n_images, size=(count, n_images))
        weights = np.vstack([np.bincount(row, minlength=n_images) for row in ids])
        # Integer additions are exact in float64 at these sample sizes.
        draws[start:start + count] = (weights @ flat).astype(np.int64).reshape(count, *series.shape[:2])
    point = series.sum(axis=-1)
    return (point[0], point[1:].reshape(len(SEEDS), 3, -1),
            draws[:, 0], draws[:, 1:].reshape(n_resamples, len(SEEDS), 3, -1))


def interval(values):
    return tuple(np.percentile(values, (2.5, 97.5)))


def resolution(low, high):
    return "positive" if low > 0 else "negative" if high < 0 else "unresolved"


def contrast_table(conditions, teacher, students, boot_teacher, boot_students, n_images):
    rows = []
    scale = 100 / n_images
    for index, condition in enumerate(conditions):
        dt = teacher[index]
        ds = students[:, 0, index]
        decision = np.sign(dt * ds.sum())
        eligible = abs(dt) * ELIGIBILITY_COUNT_FACTOR >= n_images
        low, high = interval(boot_teacher[:, index] * scale)
        row = {"condition": condition, "delta_t_pp": dt * scale, "delta_t_low": low,
               "delta_t_high": high, "delta_t_resolution": resolution(low, high),
               "eligible": eligible, "preservation": {-1: "reversed", 0: "tie", 1: "preserved"}[decision]
               if eligible else "ineligible"}
        for j, metric in enumerate(CONTRASTS):
            per_seed = students[:, j, index] * scale
            samples = boot_students[:, :, j, index].mean(axis=1) * scale
            low, high = interval(samples)
            row.update({f"{metric}_{seed}_pp": value for seed, value in zip(SEEDS, per_seed)})
            row.update({f"{metric}_mean_pp": per_seed.mean(), f"{metric}_sample_sd_pp": per_seed.std(ddof=1),
                        f"{metric}_low": low, f"{metric}_high": high, f"{metric}_resolution": resolution(low, high)})
        row["student_direction_across_seeds"] = (
            "positive" if np.all(ds > 0) else "negative" if np.all(ds < 0)
            else "zero" if not ds.any() else "mixed_or_zero"
        )
        rows.append(row)
    return rows


def rpr_table(groups, teacher, student, boot_teacher, boot_student, n_images, blocks=()):
    rows = []
    point_eligible = np.abs(teacher) * ELIGIBILITY_COUNT_FACTOR >= n_images
    bootstrap_eligible = np.abs(boot_teacher) * ELIGIBILITY_COUNT_FACTOR >= n_images
    common_masks = {}
    if len(blocks):
        blocks = np.array(blocks)
        pair_eligible = point_eligible[blocks].all(axis=-1)
        pair_bootstrap = bootstrap_eligible[:, blocks].all(axis=-1)
        for family, columns in (("common_single", slice(0, 2)), ("common_chain", slice(2, 4))):
            common_masks[family] = (blocks[:, columns].ravel(), np.repeat(pair_eligible, 2),
                                    np.repeat(pair_bootstrap, 2, axis=1))
    masks = {family: (indices, point_eligible[indices], bootstrap_eligible[:, indices])
             for family, indices in groups.items()}
    for family, (indices, eligible, reselected) in {**masks, **common_masks}.items():
        dt, ds = teacher[indices], student[indices]
        directions = np.sign(dt[eligible] * ds[eligible])
        n = int(eligible.sum())
        retained = int((directions > 0).sum())
        bt, bs = boot_teacher[:, indices], boot_student[:, indices]
        for mode in ("fixed", "reselected"):
            mask = np.broadcast_to(eligible, bt.shape) if mode == "fixed" else reselected
            sizes = mask.sum(axis=1)
            defined = sizes > 0
            rates = (mask & (bt * bs > 0)).sum(axis=1)[defined] / sizes[defined]
            pct = np.percentile(rates, (2.5, 50, 97.5)) if rates.size else ("N/A",) * 3
            rows.append({
                "family": family, "mode": mode, "total_conditions": len(indices),
                "eligible": n, "coverage": n / len(indices) if len(indices) else "N/A",
                "preserved": retained, "reversed": int((directions < 0).sum()),
                "ties": int((directions == 0).sum()), "rpr": retained / n if n else "N/A",
                "bootstrap_p025": pct[0], "bootstrap_p50": pct[1], "bootstrap_p975": pct[2],
                "bootstrap_min_eligible": sizes.min(), "bootstrap_median_eligible": np.median(sizes),
                "bootstrap_max_eligible": sizes.max(), "bootstrap_empty_fraction": (~defined).mean(),
            })
    return rows


def rq2(conditions, contrasts, teacher, students, boot_teacher, boot_students, n_images):
    detail, order = [], []
    blocks = []
    scale = 100 / n_images
    for a, b in PAIRS:
        for level in LEVELS:
            names = tuple(f"{op}_l{level}" for op in (a, b, f"{a}_then_{b}", f"{b}_then_{a}"))
            indices = [conditions.index(name) for name in names]
            blocks.append(indices)
            eligible = bool(np.all(np.abs(teacher[indices]) * ELIGIBILITY_COUNT_FACTOR >= n_images))
            block = {"pair": f"{a}+{b}", "level": level, "common_eligible": eligible}
            for role, index in zip(("A", "B", "A->B", "B->A"), indices):
                detail.append({**block, "role": role, **contrasts[index],
                               "anchored_teacher_positive": bool(teacher[index] > 0),
                               "anchored_student_positive": bool(students[:, 0, index].sum() > 0)})
            ab, ba = indices[2:]
            low, high = interval((boot_teacher[:, ab] - boot_teacher[:, ba]) * scale)
            row = {**block, "teacher_order_effect_pp": (teacher[ab] - teacher[ba]) * scale,
                   "teacher_order_effect_low": low, "teacher_order_effect_high": high}
            for j, metric in enumerate(CONTRASTS):
                effects = (students[:, j, ab] - students[:, j, ba]) * scale
                low, high = interval((boot_students[:, :, j, ab] - boot_students[:, :, j, ba]).mean(axis=1) * scale)
                row.update({f"{metric}_order_{seed}_pp": value for seed, value in zip(SEEDS, effects)})
                row.update({f"{metric}_order_mean_pp": effects.mean(),
                            f"{metric}_order_low": low, f"{metric}_order_high": high,
                            f"{metric}_order_resolution": resolution(low, high)})
            order.append(row)
    return detail, order, blocks


def report_tables(evaluation, n_resamples):
    conditions = evaluation.conditions
    correct = correct_predictions(evaluation)
    result = {
        "per_seed_accuracy": seed_accuracy(correct, conditions),
        "family_accuracy": family_accuracy(correct, conditions),
    }
    if evaluation.dataset != "cifar10.1_v6":
        return result

    n_images = evaluation.labels.shape[1]
    teacher, students, boot_teacher, boot_students = joint_counts(correct, n_resamples)
    args = (teacher, students, boot_teacher, boot_students, n_images)
    contrasts = contrast_table(conditions, *args)
    detail, order, blocks = rq2(conditions, contrasts, *args)
    groups = {"single": [conditions.index(name) for name in SINGLES],
              "chain": [conditions.index(name) for name in CHAINS]}
    events, calibration = rq3(evaluation)
    result.update({
        "condition_contrasts": contrasts,
        "rpr": rpr_table(groups, teacher, students[:, 0].sum(axis=0), boot_teacher,
                         boot_students[:, :, 0].sum(axis=1), n_images, blocks),
        "rq2_blocks": detail, "rq2_order_effects": order, "rq3_events": events,
    })
    if calibration:
        result["rq3_calibration"] = calibration
    return result


def write_report(destination, evaluation, tables, *, synthetic, n_resamples):
    if destination.exists():
        raise FileExistsError(f"output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        output = Path(tmp) / "results"
        output.mkdir()
        for name, rows in tables.items():
            with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        main = evaluation.dataset == "cifar10.1_v6"
        sources = [Path(__file__).with_name(name) for name in
                   ("dda_cross_seed.py", "dda_eval_inputs.py", "dda_rq3.py")]
        metadata = {"dataset": evaluation.dataset, "synthetic": synthetic, **evaluation.metadata,
                    "analysis_sha256": {path.name: sha256_file(path) for path in sources},
                    "table_sha256": {name: sha256_file(output / f"{name}.csv") for name in tables},
                    "python_version": platform.python_version(), "numpy_version": np.__version__,
                    "bootstrap_resamples": n_resamples if main and tables else None,
                    "bootstrap_seed": BOOTSTRAP_SEED if main and tables else None,
                    "rpr_teacher_threshold_pp": ELIGIBILITY_PP if main and tables else None,
                    "confidence_diagnostics": "rq3_calibration" in tables,
                    "tables": sorted(tables)}
        (output / "validation.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        output.rename(destination.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    try:
        evaluation = load_evaluation(args.manifest)
        tables = {} if args.validate_only else report_tables(evaluation, N_RESAMPLES)
        write_report(args.output, evaluation, tables, synthetic=False, n_resamples=N_RESAMPLES)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"Analysis failed: {error}\n")
    print(f"{evaluation.dataset}: validation passed. Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
