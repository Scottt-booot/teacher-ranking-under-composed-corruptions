"""Analysis of the unified CIFAR-10.1 v6 evaluation (Proposal §5.5).

Loads the five ``.npz`` stores produced by ``dda_eval.py`` and builds the core
accuracy matrix and the paired contrasts in percentage points:

  * Delta_T(c) = Acc(T_AR, c) - Acc(T_A, c)
  * Delta_S(c) = Acc(S_AR, c) - Acc(S_A, c)
  * G_i(c)     = Acc(S_i, c) - Acc(S0, c)

Bootstrap intervals, RPR, RQ2 and RQ3 are added as separate stages. This is a
single-seed (42) analysis, so every contrast is explicitly provisional.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from dda_config import OUTPUT_ROOT

EVAL_ROOT = OUTPUT_ROOT / "eval_cifar101_seed42"
ANALYSIS_ROOT = OUTPUT_ROOT / "analysis_cifar101_seed42"
TABLES_DIR = ANALYSIS_ROOT / "tables"

# Fixed RNG for the image-ID bootstrap so intervals are reproducible.
BOOTSTRAP_SEED = 42
N_BOOTSTRAP = 2000
CONTRASTS = ("delta_T", "delta_S", "G_A", "G_AR")

# Condition families within the fixed 25-condition order.
CLEAN_IDX = 0
SINGLE_IDX = range(1, 13)
CHAIN_IDX = range(13, 25)


def load_eval(eval_root=EVAL_ROOT):
    manifest = json.loads((eval_root / "eval_manifest.json").read_text(
        encoding="utf-8"))
    conditions = manifest["conditions"]
    models = manifest["model_order"]
    stores = {}
    for name in models:
        bundle = np.load(eval_root / "npz" / f"{name}.npz")
        stores[name] = {
            "logits": bundle["logits"],
            "prediction": bundle["prediction"],
            "label": bundle["label"],
        }
    labels = stores[models[0]]["label"]
    if not all(np.array_equal(stores[m]["label"], labels) for m in models):
        raise ValueError("all models must share the same labels")
    return conditions, models, stores, labels


def accuracy_matrix(models, stores):
    """Return percent accuracy with shape (n_models, n_conditions)."""
    n_conditions = stores[models[0]]["prediction"].shape[0]
    acc = np.empty((len(models), n_conditions), dtype=np.float64)
    for i, name in enumerate(models):
        correct = stores[name]["prediction"] == stores[name]["label"][None, :]
        acc[i] = 100.0 * correct.mean(axis=1)
    return acc


def difference_table(conditions, models, acc):
    idx = {name: i for i, name in enumerate(models)}
    rows = []
    for c, condition in enumerate(conditions):
        t_a, t_ar = acc[idx["T_A"], c], acc[idx["T_AR"], c]
        s0, s_a, s_ar = acc[idx["S0"], c], acc[idx["S_A"], c], acc[idx["S_AR"], c]
        rows.append({
            "condition": condition,
            "acc_T_A": t_a, "acc_T_AR": t_ar,
            "acc_S0": s0, "acc_S_A": s_a, "acc_S_AR": s_ar,
            "delta_T": t_ar - t_a,
            "delta_S": s_ar - s_a,
            "G_A": s_a - s0,
            "G_AR": s_ar - s0,
        })
    return rows


def family_summary(models, acc):
    idx = {name: i for i, name in enumerate(models)}
    summary = []
    for name in models:
        row = acc[idx[name]]
        summary.append({
            "model": name,
            "clean": row[CLEAN_IDX],
            "mean_12_singles": row[SINGLE_IDX].mean(),
            "mean_12_chains": row[CHAIN_IDX].mean(),
            "all_25_mean": row.mean(),
        })
    return summary


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_core():
    conditions, models, stores, labels = load_eval()
    acc = accuracy_matrix(models, stores)

    # Wide accuracy matrix.
    wide_path = TABLES_DIR / "accuracy_matrix.csv"
    wide_rows = [{"model": m, **{c: f"{acc[i, j]:.4f}" for j, c in enumerate(conditions)}}
                 for i, m in enumerate(models)]
    write_csv(wide_path, wide_rows, ["model", *conditions])

    # Per-condition paired contrasts.
    diff_rows = difference_table(conditions, models, acc)
    diff_fields = ["condition", "acc_T_A", "acc_T_AR", "acc_S0", "acc_S_A",
                   "acc_S_AR", "delta_T", "delta_S", "G_A", "G_AR"]
    formatted = [{k: (f"{v:.4f}" if isinstance(v, float) else v)
                  for k, v in row.items()} for row in diff_rows]
    write_csv(TABLES_DIR / "difference_table.csv", formatted, diff_fields)

    # Family means.
    summary = family_summary(models, acc)
    sum_fields = ["model", "clean", "mean_12_singles", "mean_12_chains", "all_25_mean"]
    sum_formatted = [{k: (f"{v:.4f}" if isinstance(v, float) else v)
                      for k, v in row.items()} for row in summary]
    write_csv(TABLES_DIR / "family_summary.csv", sum_formatted, sum_fields)

    print("Family summary (percent, single seed 42):")
    for row in summary:
        print(f"  {row['model']:<5} clean {row['clean']:6.2f}  singles "
              f"{row['mean_12_singles']:6.2f}  chains {row['mean_12_chains']:6.2f}  "
              f"all25 {row['all_25_mean']:6.2f}")
    print("\nPer-condition contrasts (pp):")
    print(f"  {'condition':<26}{'delta_T':>9}{'delta_S':>9}{'G_A':>8}{'G_AR':>8}")
    for row in diff_rows:
        print(f"  {row['condition']:<26}{row['delta_T']:9.2f}{row['delta_S']:9.2f}"
              f"{row['G_A']:8.2f}{row['G_AR']:8.2f}")
    print(f"\nTables written to {TABLES_DIR}")
    return conditions, models, stores, labels, acc


def _correctness_matrix(models, stores):
    return np.stack([
        (stores[m]["prediction"] == stores[m]["label"][None, :]).astype(np.float32)
        for m in models
    ])  # (n_models, n_conditions, n_images)


def bootstrap_contrasts(conditions, models, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """Joint image-ID bootstrap. Returns point contrasts and percentile CIs."""
    _, _, stores, labels = load_eval()
    n_images = len(labels)
    correct = _correctness_matrix(models, stores)  # (M, C, N)
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, n_images, size=(n_boot, n_images))

    # Resample weighting matrix P[i, b] = frequency of id i in resample b.
    weights = np.zeros((n_images, n_boot), dtype=np.float32)
    for b in range(n_boot):
        weights[:, b] = np.bincount(ids[b], minlength=n_images) / n_images

    idx = {name: i for i, name in enumerate(models)}
    acc_boot = {m: correct[idx[m]] @ weights for m in models}  # (C, B)

    # Empirical point estimates on the full 2,000 images, in percentage points.
    acc_emp = correct.mean(axis=2)  # (M, C)
    point = 100.0 * np.stack([
        acc_emp[idx["T_AR"]] - acc_emp[idx["T_A"]],
        acc_emp[idx["S_AR"]] - acc_emp[idx["S_A"]],
        acc_emp[idx["S_A"]] - acc_emp[idx["S0"]],
        acc_emp[idx["S_AR"]] - acc_emp[idx["S0"]],
    ], axis=0)  # (4, C)

    boot_contrasts = 100.0 * np.stack([
        acc_boot["T_AR"] - acc_boot["T_A"],
        acc_boot["S_AR"] - acc_boot["S_A"],
        acc_boot["S_A"] - acc_boot["S0"],
        acc_boot["S_AR"] - acc_boot["S0"],
    ], axis=0)  # (4, C, B), in pp

    lo = np.percentile(boot_contrasts, 2.5, axis=2)
    hi = np.percentile(boot_contrasts, 97.5, axis=2)

    rows = []
    for k, contrast in enumerate(CONTRASTS):
        for c, condition in enumerate(conditions):
            resolved = not (lo[k, c] <= 0 <= hi[k, c])
            rows.append({
                "condition": condition,
                "contrast": contrast,
                "point": f"{point[k, c]:.4f}",
                "ci_low": f"{lo[k, c]:.4f}",
                "ci_high": f"{hi[k, c]:.4f}",
                "resolved": resolved,
                "sign": ("positive" if point[k, c] > 0 else
                         "negative" if point[k, c] < 0 else "zero"),
            })
    write_csv(TABLES_DIR / "bootstrap_intervals.csv", rows,
              ["condition", "contrast", "point", "ci_low", "ci_high",
               "resolved", "sign"])
    np.savez(ANALYSIS_ROOT / "bootstrap_distributions.npz",
             contrasts=boot_contrasts, conditions=np.array(conditions),
             contrast_names=np.array(CONTRASTS), units="pp")

    print(f"Bootstrap {n_boot} resamples (joint image IDs, seed {seed}):")
    for contrast in CONTRASTS:
        k = CONTRASTS.index(contrast)
        n_resolved = sum(1 for c in range(len(conditions))
                         if not (lo[k, c] <= 0 <= hi[k, c]))
        print(f"  {contrast:<8} resolved direction in {n_resolved}/"
              f"{len(conditions)} conditions")
    print(f"  Tables -> {TABLES_DIR / 'bootstrap_intervals.csv'}")
    return boot_contrasts, lo, hi


def _empirical_contrasts(models, acc):
    """Return per-condition delta_T and delta_S (pp) from the accuracy matrix."""
    idx = {name: i for i, name in enumerate(models)}
    delta_t = acc[idx["T_AR"]] - acc[idx["T_A"]]
    delta_s = acc[idx["S_AR"]] - acc[idx["S_A"]]
    return delta_t, delta_s


def _primary_category(dt_count, ds_count):
    """Proposal-faithful category; a tie requires an exact zero student gap."""
    if ds_count == 0:
        return "tie"
    if np.sign(dt_count) == np.sign(ds_count):
        return "same-sign"
    return "reversal"


def _sensitivity_category(dt_count, ds_count, threshold=10):
    """Optional student-side effect-size filter (0.5 pp = 10 net correct)."""
    if abs(ds_count) < threshold:
        return "sub-threshold"
    if np.sign(dt_count) == np.sign(ds_count):
        return "same-sign"
    return "reversal"


def _integer_contrasts(models, stores):
    """Net correct-prediction counts for teacher and student, per condition."""
    def correct(name):
        return (stores[name]["prediction"] ==
                stores[name]["label"][None, :])
    dt_count = correct("T_AR").sum(axis=1) - correct("T_A").sum(axis=1)
    ds_count = correct("S_AR").sum(axis=1) - correct("S_A").sum(axis=1)
    return dt_count.astype(np.int64), ds_count.astype(np.int64)


def rpr_stage():
    conditions, models, stores, _labels = load_eval()
    acc = accuracy_matrix(models, stores)
    delta_t, delta_s = _empirical_contrasts(models, acc)
    dt_count, ds_count = _integer_contrasts(models, stores)

    # Per-condition eligibility (teacher 0.5 pp = 10 net correct) and both
    # classifications: proposal-faithful and the student-threshold sensitivity.
    per_condition = []
    for c, condition in enumerate(conditions):
        eligible = abs(dt_count[c]) >= 10
        primary = (_primary_category(dt_count[c], ds_count[c])
                   if eligible else "not-eligible")
        sensitivity = (_sensitivity_category(dt_count[c], ds_count[c])
                       if eligible else "not-eligible")
        per_condition.append({
            "condition": condition,
            "delta_T": f"{delta_t[c]:.4f}",
            "delta_S": f"{delta_s[c]:.4f}",
            "dT_net_correct": int(dt_count[c]),
            "dS_net_correct": int(ds_count[c]),
            "eligible": eligible,
            "primary_category": primary,
            "sensitivity_category": sensitivity,
        })
    write_csv(TABLES_DIR / "rpr_condition_classification.csv", per_condition,
              ["condition", "delta_T", "delta_S", "dT_net_correct",
               "dS_net_correct", "eligible", "primary_category",
               "sensitivity_category"])

    families = {
        "all_25": range(len(conditions)),
        "singles_12": SINGLE_IDX,
        "chains_12": CHAIN_IDX,
    }
    summary = []
    for family, indices in families.items():
        indices = list(indices)
        eligible_idx = [c for c in indices if abs(dt_count[c]) >= 10]
        primary_counts = {"same-sign": 0, "reversal": 0, "tie": 0}
        sens_same, sub_threshold = 0, 0
        for c in eligible_idx:
            primary_counts[_primary_category(dt_count[c], ds_count[c])] += 1
            sens = _sensitivity_category(dt_count[c], ds_count[c])
            if sens == "same-sign":
                sens_same += 1
            elif sens == "sub-threshold":
                sub_threshold += 1
        n_eligible = len(eligible_idx)
        rpr = (primary_counts["same-sign"] / n_eligible) if n_eligible else None
        rpr_sens = (sens_same / n_eligible) if n_eligible else None
        summary.append({
            "family": family,
            "n_conditions": len(indices),
            "eligible": n_eligible,
            "coverage": f"{n_eligible / len(indices):.4f}",
            "same_sign": primary_counts["same-sign"],
            "reversal": primary_counts["reversal"],
            "tie": primary_counts["tie"],
            "RPR": ("N/A" if rpr is None else f"{rpr:.4f}"),
            "sub_threshold": sub_threshold,
            "RPR_sensitivity": ("N/A" if rpr_sens is None
                                else f"{rpr_sens:.4f}"),
        })
    write_csv(TABLES_DIR / "rpr_summary.csv", summary,
              ["family", "n_conditions", "eligible", "coverage", "same_sign",
               "reversal", "tie", "RPR", "sub_threshold", "RPR_sensitivity"])

    print("Single-seed (42) provisional RPR; formal RPR needs three-seed means:")
    for row in summary:
        print(f"  {row['family']:<11} eligible {row['eligible']}/{row['n_conditions']} "
              f"RPR {row['RPR']} (sensitivity {row['RPR_sensitivity']})  same-sign "
              f"{row['same_sign']} reversal {row['reversal']} tie {row['tie']}")
    print(f"  Tables -> {TABLES_DIR / 'rpr_summary.csv'}")


# Operator pairs for RQ2: each block holds A, B, A->B and B->A at three levels.
RQ2_BLOCKS = [
    {"pair": "noise_jpeg", "a": "noise", "b": "jpeg",
     "chain_ab": "noise_then_jpeg", "chain_ba": "jpeg_then_noise"},
    {"pair": "blur_pixelation", "a": "blur", "b": "pixelation",
     "chain_ab": "blur_then_pixelation", "chain_ba": "pixelation_then_blur"},
]
RQ2_ROLES = (("A", "a"), ("B", "b"), ("A->B", "chain_ab"), ("B->A", "chain_ba"))


def rq2_stage():
    conditions, models, stores, _labels = load_eval()
    cidx = {name: i for i, name in enumerate(conditions)}
    midx = {name: i for i, name in enumerate(models)}
    acc = accuracy_matrix(models, stores)

    detail, summary = [], []
    for block in RQ2_BLOCKS:
        for level in (1, 2, 3):
            named = {
                "A": f"{block['a']}_l{level}",
                "B": f"{block['b']}_l{level}",
                "A->B": f"{block['chain_ab']}_l{level}",
                "B->A": f"{block['chain_ba']}_l{level}",
            }
            cond_idx = {role: cidx[name] for role, name in named.items()}
            block_dts, block_dss = {}, {}
            for role in ("A", "B", "A->B", "B->A"):
                c = cond_idx[role]
                dt = acc[midx["T_AR"], c] - acc[midx["T_A"], c]
                ds = acc[midx["S_AR"], c] - acc[midx["S_A"], c]
                block_dts[role], block_dss[role] = dt, ds
                detail.append({
                    "pair": block["pair"], "level": level, "role": role,
                    "condition": named[role],
                    "acc_T_A": f"{acc[midx['T_A'], c]:.4f}",
                    "acc_T_AR": f"{acc[midx['T_AR'], c]:.4f}",
                    "acc_S0": f"{acc[midx['S0'], c]:.4f}",
                    "acc_S_A": f"{acc[midx['S_A'], c]:.4f}",
                    "acc_S_AR": f"{acc[midx['S_AR'], c]:.4f}",
                    "delta_T": f"{dt:.4f}", "delta_S": f"{ds:.4f}",
                    "teacher_positive": dt > 0,
                    "student_positive": ds > 0,
                })

            common_eligible = all(abs(block_dts[r]) >= 0.5
                                  for r in ("A", "B", "A->B", "B->A"))
            row = {
                "pair": block["pair"], "level": level,
                "common_eligibility": common_eligible,
                "teacher_order_effect":
                    f"{block_dts['A->B'] - block_dts['B->A']:.4f}",
                "student_order_effect":
                    f"{block_dss['A->B'] - block_dss['B->A']:.4f}",
                "teacher_positive_count":
                    sum(block_dts[r] > 0 for r in block_dts),
                "student_positive_count":
                    sum(block_dss[r] > 0 for r in block_dss),
            }
            for m in models:
                row[f"order_effect_{m}"] = (
                    f"{acc[midx[m], cond_idx['A->B']] - acc[midx[m], cond_idx['B->A']]:.4f}")
            summary.append(row)

    write_csv(TABLES_DIR / "rq2_block_conditions.csv", detail,
              ["pair", "level", "role", "condition", "acc_T_A", "acc_T_AR",
               "acc_S0", "acc_S_A", "acc_S_AR", "delta_T", "delta_S",
               "teacher_positive", "student_positive"])
    sum_fields = ["pair", "level", "common_eligibility",
                  "teacher_order_effect", "student_order_effect",
                  "teacher_positive_count", "student_positive_count"] + \
                 [f"order_effect_{m}" for m in models]
    write_csv(TABLES_DIR / "rq2_block_summary.csv", summary, sum_fields)

    print("RQ2 blocks (A, B, A->B, B->A):")
    for row in summary:
        print(f"  {row['pair']:<14} l{row['level']} common-elig "
              f"{row['common_eligibility']} teacher-pos {row['teacher_positive_count']}/4 "
              f"student-pos {row['student_positive_count']}/4 order-effect dT "
              f"{row['teacher_order_effect']} dS {row['student_order_effect']}")
    print(f"  Tables -> {TABLES_DIR / 'rq2_block_summary.csv'}")


ECE_BINS = 15
Q_THRESHOLD = 0.9
RQ3_FAMILIES = {
    "clean": [0],
    "singles": list(SINGLE_IDX),
    "chains": list(CHAIN_IDX),
    "all25": list(range(25)),
}


def _softmax(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def _flat_store(store, cond_indices):
    logits = store["logits"][cond_indices].reshape(-1, 10)
    pred = store["prediction"][cond_indices].reshape(-1)
    label = np.broadcast_to(store["label"][None, :],
                            store["prediction"].shape)[cond_indices].reshape(-1)
    return logits, pred, label


def _scalar_prob_metrics(logits, label):
    probs = _softmax(logits)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == label).astype(np.float64)
    error = 1.0 - correct

    true_prob = np.clip(probs[np.arange(len(label)), label], 1e-12, 1.0)
    nll = float(-np.log(true_prob).mean())

    # ECE with 15 fixed equal-width confidence bins.
    ece = 0.0
    bin_edges = np.linspace(0.0, 1.0, ECE_BINS + 1)
    for b in range(ECE_BINS):
        if b == 0:
            in_bin = (conf >= bin_edges[b]) & (conf <= bin_edges[b + 1])
        else:
            in_bin = (conf > bin_edges[b]) & (conf <= bin_edges[b + 1])
        if in_bin.sum() > 0:
            ece += (in_bin.mean() *
                    abs(conf[in_bin].mean() - correct[in_bin].mean()))

    entropy = float((-probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1).mean())
    top2 = np.sort(probs, axis=1)[:, -2:]
    margin = float((top2[:, 1] - top2[:, 0]).mean())

    high = conf >= Q_THRESHOLD
    joint_error = float(error[high].sum() / len(label))
    cond_error = (float(error[high].mean()) if high.sum() > 0 else None)

    return {
        "n": len(label),
        "NLL": nll,
        "ECE": float(ece),
        "mean_confidence": float(conf.mean()),
        "mean_entropy": entropy,
        "mean_top2_margin": margin,
        "P_error_and_conf_high": joint_error,
        "P_error_given_conf_high": cond_error,
        "high_conf_count": int(high.sum()),
    }


def rq3_stage():
    conditions, models, stores, _labels = load_eval()

    # Probability diagnostics: per condition and family-pooled, for every model.
    prob_rows = []
    for m in models:
        store = stores[m]
        for c, condition in enumerate(conditions):
            flat = _flat_store(store, [c])
            metrics = _scalar_prob_metrics(flat[0], flat[2])
            prob_rows.append({"model": m, "scope": "condition", "name": condition,
                              **_fmt_metrics(metrics)})
        for family, indices in RQ3_FAMILIES.items():
            flat = _flat_store(store, indices)
            metrics = _scalar_prob_metrics(flat[0], flat[2])
            prob_rows.append({"model": m, "scope": "family", "name": family,
                              **_fmt_metrics(metrics)})
    prob_fields = ["model", "scope", "name", "n", "NLL", "ECE", "mean_confidence",
                   "mean_entropy", "mean_top2_margin", "P_error_and_conf_high",
                   "P_error_given_conf_high", "high_conf_count"]
    write_csv(TABLES_DIR / "rq3_probability_diagnostics.csv", prob_rows, prob_fields)

    # Benefit/harm decomposition relative to the CE baseline S0.
    bh_rows = []
    s0_correct = (stores["S0"]["prediction"] ==
                  stores["S0"]["label"][None, :])
    for kd_group, teacher in (("S_A", "T_A"), ("S_AR", "T_AR")):
        kd_correct = (stores[kd_group]["prediction"] ==
                      stores[kd_group]["label"][None, :])
        t_correct = (stores[teacher]["prediction"] ==
                     stores[teacher]["label"][None, :])
        for c, condition in enumerate(conditions):
            bh_rows.append(_benefit_harm_row(
                kd_group, condition, s0_correct[c], kd_correct[c], t_correct[c]))
        for family, indices in RQ3_FAMILIES.items():
            bh_rows.append(_benefit_harm_row(
                kd_group, family,
                np.concatenate([s0_correct[c] for c in indices]),
                np.concatenate([kd_correct[c] for c in indices]),
                np.concatenate([t_correct[c] for c in indices]),
                scope="family"))
    bh_fields = ["model", "scope", "name", "n", "benefit_pct", "harm_pct",
                 "net_pct", "teacher_correct_student_wrong_pct"]
    write_csv(TABLES_DIR / "rq3_benefit_harm.csv", bh_rows, bh_fields)

    print("RQ3 family-pooled calibration (NLL / ECE / P(error|conf>=0.9)):")
    for m in models:
        store = stores[m]
        flat = _flat_store(store, RQ3_FAMILIES["all25"])
        met = _scalar_prob_metrics(flat[0], flat[2])
        cond = met["P_error_given_conf_high"]
        print(f"  {m:<5} NLL {met['NLL']:.4f}  ECE {met['ECE']:.4f}  "
              f"P(err|high) {'N/A' if cond is None else f'{cond:.4f}'}")
    print(f"  Tables -> {TABLES_DIR}")


def _fmt_metrics(metrics):
    out = {}
    for key, value in metrics.items():
        if key in ("n", "high_conf_count"):
            out[key] = value
        elif value is None:
            out[key] = "N/A"
        else:
            out[key] = f"{value:.4f}"
    return out


def _benefit_harm_row(model, name, s0_ok, kd_ok, teacher_ok, scope="condition"):
    n = len(s0_ok)
    benefit = np.sum(~s0_ok & kd_ok)
    harm = np.sum(s0_ok & ~kd_ok)
    tcs_wrong = np.sum(teacher_ok & ~kd_ok)
    return {
        "model": model, "scope": scope, "name": name, "n": n,
        "benefit_pct": f"{100.0 * benefit / n:.4f}",
        "harm_pct": f"{100.0 * harm / n:.4f}",
        "net_pct": f"{100.0 * (benefit - harm) / n:.4f}",
        "teacher_correct_student_wrong_pct": f"{100.0 * tcs_wrong / n:.4f}",
    }


FIGURES_DIR = ANALYSIS_ROOT / "figures"

# Distinct, color-blind-safe palette; teachers are dashed, students are solid.
MODEL_STYLE = {
    "T_A": {"color": "#e15759", "linestyle": "--"},
    "T_AR": {"color": "#f28e2b", "linestyle": "--"},
    "S0": {"color": "#4e79a7", "linestyle": "-"},
    "S_A": {"color": "#59a14f", "linestyle": "-"},
    "S_AR": {"color": "#76b7b2", "linestyle": "-"},
}
CATEGORY_COLOR = {"same-sign": "#59a14f", "reversal": "#e15759",
                  "tie": "#bab0ac", "not-eligible": "#79706e"}


def figures_stage():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conditions, models, stores, _labels = load_eval()
    cidx = {name: i for i, name in enumerate(conditions)}
    midx = {name: i for i, name in enumerate(models)}
    acc = accuracy_matrix(models, stores)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    def severity_figure(groups, title, filename):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for ax, (label, prefix) in zip(axes.flat, groups):
            for m in models:
                vals = [acc[midx[m], cidx[f"{prefix}_l{lv}"]] for lv in (1, 2, 3)]
                ax.plot((1, 2, 3), vals, marker="o", label=m,
                        **MODEL_STYLE[m])
            ax.set_title(label)
            ax.set_xlabel("severity level")
            ax.set_ylabel("accuracy (%)")
            ax.set_xticks((1, 2, 3))
            ax.grid(alpha=0.3)
        axes.flat[0].legend(fontsize=8, ncol=2)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / filename, dpi=150)
        plt.close(fig)

    severity_figure(
        (("Gaussian noise", "noise"), ("JPEG compression", "jpeg"),
         ("Motion blur", "blur"), ("Pixelation", "pixelation")),
        "Single-corruption accuracy on CIFAR-10.1 (seed 42)",
        "fig1_single_severity.png")
    severity_figure(
        (("noise -> jpeg", "noise_then_jpeg"),
         ("jpeg -> noise", "jpeg_then_noise"),
         ("blur -> pixelation", "blur_then_pixelation"),
         ("pixelation -> blur", "pixelation_then_blur")),
        "Ordered-chain accuracy on CIFAR-10.1 (seed 42)",
        "fig2_chain_severity.png")

    # Scatter: student contrast against teacher contrast (primary category).
    delta_t, delta_s = _empirical_contrasts(models, acc)
    dt_count, ds_count = _integer_contrasts(models, stores)
    fig, ax = plt.subplots(figsize=(7, 6))
    for c, condition in enumerate(conditions):
        eligible = abs(dt_count[c]) >= 10
        category = (_primary_category(dt_count[c], ds_count[c])
                    if eligible else "not-eligible")
        ax.scatter(delta_t[c], delta_s[c], color=CATEGORY_COLOR[category],
                   s=45, edgecolor="black", linewidth=0.4)
    limit = max(abs(delta_t).max(), abs(delta_s).max()) + 2
    ax.plot((-limit, limit), (-limit, limit), color="gray", linestyle=":",
            label="y = x (no attenuation)")
    ax.axhline(0, color="black", linewidth=0.7)
    ax.axvline(0, color="black", linewidth=0.7)
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=v,
                          label=k, markersize=8) for k, v in CATEGORY_COLOR.items()]
    ax.legend(handles=handles + [plt.Line2D([0], [0], color="gray", linestyle=":",
              label="y = x")], fontsize=8)
    ax.set_xlabel("teacher contrast Delta_T (pp)")
    ax.set_ylabel("student contrast Delta_S (pp)")
    ax.set_title("Ordering preservation: student vs teacher contrast")
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_contrast_scatter.png", dpi=150)
    plt.close(fig)

    # Family-level G for the two KD groups.
    families = ["clean", "singles", "chains", "all25"]
    g_values = {g: [] for g in ("S_A", "S_AR")}
    for g in g_values:
        for family in families:
            indices = RQ3_FAMILIES[family]
            g_values[g].append(acc[midx[g], indices].mean() -
                               acc[midx["S0"], indices].mean())
    x = np.arange(len(families))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - 0.2, g_values["S_A"], 0.4, label="G_A", color="#59a14f")
    ax.bar(x + 0.2, g_values["S_AR"], 0.4, label="G_AR", color="#76b7b2")
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(families)
    ax.set_ylabel("baseline-relative gain G (pp)")
    ax.set_title("KD benefit over the CE baseline by condition family")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_family_gains.png", dpi=150)
    plt.close(fig)

    # Reliability diagrams over all 25 conditions.
    fig, ax = plt.subplots(figsize=(7, 6))
    edges = np.linspace(0, 1, ECE_BINS + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    for m in models:
        flat = _flat_store(stores[m], RQ3_FAMILIES["all25"])
        probs = _softmax(flat[0])
        conf = probs.max(axis=1)
        correct = (probs.argmax(1) == flat[2])
        bin_acc = np.full(ECE_BINS, np.nan)
        for b in range(ECE_BINS):
            in_bin = (conf > edges[b]) & (conf <= edges[b + 1])
            if in_bin.sum() > 0:
                bin_acc[b] = correct[in_bin].mean()
        ax.plot(centers, bin_acc, marker="o", markersize=3, label=m,
                **MODEL_STYLE[m])
    ax.plot((0, 1), (0, 1), color="black", linestyle=":", label="perfect")
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.set_title("Reliability diagram (pooled across 25 conditions)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_reliability.png", dpi=150)
    plt.close(fig)

    print(f"Figures written to {FIGURES_DIR}")


def rpr_bootstrap_stage(n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """Two proposal-required stability views over the joint image-ID bootstrap."""
    conditions, models, stores, labels = load_eval()
    n_images = len(labels)
    correct = _correctness_matrix(models, stores)  # (M, C, N)
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, n_images, size=(n_boot, n_images))

    # Integer resample counts: count_mat[i, b] = occurrences of id i in b.
    count_mat = np.zeros((n_images, n_boot), dtype=np.int64)
    for b in range(n_boot):
        count_mat[:, b] = np.bincount(ids[b], minlength=n_images)

    midx = {name: i for i, name in enumerate(models)}
    resampled_correct = {
        m: correct[midx[m]].astype(np.int64) @ count_mat for m in models
    }  # (C, B)
    dT_boot = resampled_correct["T_AR"] - resampled_correct["T_A"]
    dS_boot = resampled_correct["S_AR"] - resampled_correct["S_A"]

    student_zero = dS_boot == 0
    same = (np.sign(dT_boot) == np.sign(dS_boot)) & ~student_zero
    reversal = (np.sign(dT_boot) != np.sign(dS_boot)) & ~student_zero

    # View 1: keep the original eligible set fixed.
    dT_full, _dS_full = _integer_contrasts(models, stores)
    fixed_eligible = np.abs(dT_full) >= 10
    n_fixed = int(fixed_eligible.sum())
    same_fixed = same[fixed_eligible].sum(axis=0)
    reversal_fixed = reversal[fixed_eligible].sum(axis=0)
    tie_fixed = student_zero[fixed_eligible].sum(axis=0)
    rpr_fixed = same_fixed / n_fixed

    # View 2: reapply the teacher 0.5 pp filter within each resample.
    eligible_boot = np.abs(dT_boot) >= 10
    eligible_count = eligible_boot.sum(axis=0)
    same_refilter = (same & eligible_boot).sum(axis=0)
    empty = eligible_count == 0
    rpr_refilter = np.where(
        eligible_count > 0, same_refilter / np.maximum(eligible_count, 1), np.nan)

    def pct(arr, q):
        return float(np.percentile(arr, q))

    summary = [
        {"version": "fixed_eligible", "resamples": n_boot,
         "empty_set_fraction": 0.0,
         "mean_eligible": n_fixed, "min_eligible": n_fixed,
         "mean_RPR": f"{rpr_fixed.mean():.4f}",
         "RPR_p2.5": f"{pct(rpr_fixed, 2.5):.4f}",
         "RPR_p97.5": f"{pct(rpr_fixed, 97.5):.4f}",
         "mean_same_sign": f"{same_fixed.mean():.3f}",
         "mean_reversal": f"{reversal_fixed.mean():.3f}",
         "mean_tie": f"{tie_fixed.mean():.3f}"},
        {"version": "refiltered_eligible", "resamples": n_boot,
         "empty_set_fraction": f"{empty.mean():.4f}",
         "mean_eligible": f"{eligible_count.mean():.3f}",
         "min_eligible": int(eligible_count.min()),
         "mean_RPR": f"{np.nanmean(rpr_refilter):.4f}",
         "RPR_p2.5": f"{np.nanpercentile(rpr_refilter, 2.5):.4f}",
         "RPR_p97.5": f"{np.nanpercentile(rpr_refilter, 97.5):.4f}",
         "mean_same_sign": f"{same_refilter.mean():.3f}",
         "mean_reversal": "", "mean_tie": ""},
    ]
    write_csv(TABLES_DIR / "rpr_bootstrap_stability.csv", summary,
              ["version", "resamples", "empty_set_fraction", "mean_eligible",
               "min_eligible", "mean_RPR", "RPR_p2.5", "RPR_p97.5",
               "mean_same_sign", "mean_reversal", "mean_tie"])
    np.savez(ANALYSIS_ROOT / "rpr_bootstrap_arrays.npz",
             rpr_fixed=rpr_fixed, rpr_refilter=rpr_refilter,
             eligible_count=eligible_count, empty=empty)

    print(f"RPR bootstrap stability over {n_boot} resamples:")
    print(f"  fixed:      mean RPR {rpr_fixed.mean():.4f} "
          f"[{pct(rpr_fixed, 2.5):.4f}, {pct(rpr_fixed, 97.5):.4f}]")
    print(f"  refiltered: mean RPR {np.nanmean(rpr_refilter):.4f} "
          f"[{np.nanpercentile(rpr_refilter, 2.5):.4f}, "
          f"{np.nanpercentile(rpr_refilter, 97.5):.4f}], empty-set fraction "
          f"{empty.mean():.4f}")
    print(f"  Tables -> {TABLES_DIR / 'rpr_bootstrap_stability.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",
                        choices=("core", "bootstrap", "rpr", "rpr_boot",
                                 "rq2", "rq3", "figures", "all"),
                        default="all")
    args = parser.parse_args()
    if args.stage in ("core", "all"):
        run_core()
    if args.stage in ("bootstrap", "all"):
        bootstrap_contrasts(*load_eval()[:2])
    if args.stage in ("rpr", "all"):
        rpr_stage()
    if args.stage in ("rpr_boot", "all"):
        rpr_bootstrap_stage()
    if args.stage in ("rq2", "all"):
        rq2_stage()
    if args.stage in ("rq3", "all"):
        rq3_stage()
    if args.stage in ("figures", "all"):
        figures_stage()


if __name__ == "__main__":
    main()
