"""Exploratory paired benefit, harm, and probability diagnostics."""

import numpy as np

from dda_eval_inputs import CLASSES, SEEDS, TEACHERS


def probability_metrics(scores, labels, predictions):
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    normalizer = exp.sum(axis=1)
    probs = exp / normalizer[:, None]
    best_two = np.partition(probs, -2, axis=1)[:, -2:]
    confidence = best_two[:, 1]
    wrong = predictions != labels
    high = confidence >= 0.9
    n = len(labels)
    ece = 0.0
    bins = np.clip(np.searchsorted(np.linspace(0, 1, 16), confidence) - 1, 0, 14)
    for index in range(15):
        mask = bins == index
        count = int(mask.sum())
        if count:
            ece += count / n * abs(confidence[mask].mean() - (~wrong[mask]).mean())
    high_error = int((wrong & high).sum())
    log_probs = shifted - np.log(normalizer)[:, None]
    return {
        "n": n, "nll": float(-log_probs[np.arange(n), labels].mean()), "ece": ece,
        "mean_confidence": float(confidence.mean()),
        "mean_entropy": float(-(probs * log_probs).sum(axis=1).mean()),
        "mean_top2_margin": float((best_two[:, 1] - best_two[:, 0]).mean()),
        "high_conf_count": int(high.sum()), "high_conf_error_count": high_error,
        "p_error_and_high_conf": high_error / n,
        "p_error_given_high_conf": high_error / int(high.sum()) if high.any() else "N/A",
    }, high


def rq3(evaluation):
    events, calibration = [], []
    for seed in SEEDS:
        predictions = evaluation.predictions[seed]
        for index, condition in enumerate(evaluation.conditions):
            labels = evaluation.labels[index]
            outputs = {model: values[index] for model, values in predictions.items()}
            t_a, t_ar = (outputs[model] for model in TEACHERS)
            disagree = t_a != t_ar
            high_conf = {}
            for model, scores in evaluation.logits[seed].items():
                metrics, high_conf[model] = probability_metrics(scores[index], labels, outputs[model])
                calibration.append({"seed": seed, "condition": condition, "model": model, **metrics})

            baseline_ok = outputs["S0"] == labels
            for student, teacher in (("S_A", "T_A"), ("S_AR", "T_AR")):
                student_ok = outputs[student] == labels
                teacher_ok = outputs[teacher] == labels
                benefit = ~baseline_ok & student_ok
                harm = baseline_ok & ~student_ok
                shared_wrong = ~student_ok & ~teacher_ok
                groups = [
                    ("all", "all", np.ones(len(labels), dtype=bool)),
                    ("teacher_correct", "yes", teacher_ok),
                    ("teacher_correct", "no", ~teacher_ok),
                    ("teachers_disagree", "yes", disagree),
                    ("teachers_disagree", "no", ~disagree),
                    *(("class", name, labels == j) for j, name in enumerate(CLASSES)),
                ]
                if teacher in high_conf:
                    high_error = ~teacher_ok & high_conf[teacher]
                    groups.extend((("teacher_high_conf_error", "yes", high_error),
                                   ("teacher_high_conf_error", "no", ~high_error)))
                for stratum, value, mask in groups:
                    n = int(mask.sum())
                    gain = int((mask & benefit).sum())
                    loss = int((mask & harm).sum())
                    net = gain - loss
                    if net != int((mask & student_ok).sum()) - int((mask & baseline_ok).sum()):
                        raise ValueError(f"benefit/harm identity fails for {seed}/{condition}/{student}")
                    events.append({
                        "seed": seed, "condition": condition, "student": student, "teacher": teacher,
                        "stratum": stratum, "value": value, "n": n, "benefit": gain, "harm": loss,
                        "benefit_pct": 100 * gain / n if n else "N/A",
                        "harm_pct": 100 * loss / n if n else "N/A",
                        "net_pp": 100 * net / n if n else "N/A",
                        "student_wrong": int((mask & ~student_ok).sum()),
                        "teacher_correct_student_wrong": int((mask & teacher_ok & ~student_ok).sum()),
                        "both_wrong": int((mask & shared_wrong).sum()),
                        "same_wrong_class": int((mask & shared_wrong
                                                 & (outputs[student] == outputs[teacher])).sum()),
                    })
    return events, calibration
