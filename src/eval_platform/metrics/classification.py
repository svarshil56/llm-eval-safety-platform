"""Binary confusion matrix and classification metrics with safe zero-denominator handling."""

from __future__ import annotations

from collections.abc import Sequence

from eval_platform.metrics.schemas import ClassificationMetrics, ConfusionMatrix


def compute_confusion_matrix(
    expected_outcomes: Sequence[bool],
    predicted_outcomes: Sequence[bool],
) -> ConfusionMatrix:
    """Compute TP, TN, FP, FN where positive class is expected PASS (True)."""
    if len(expected_outcomes) != len(predicted_outcomes):
        raise ValueError(
            "expected_outcomes and predicted_outcomes must have the same length"
        )

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    for expected, predicted in zip(expected_outcomes, predicted_outcomes, strict=True):
        if expected and predicted:
            tp += 1
        elif not expected and not predicted:
            tn += 1
        elif not expected and predicted:
            fp += 1
        else:
            fn += 1

    return ConfusionMatrix(tp=tp, tn=tn, fp=fp, fn=fn)


def compute_classification_metrics(
    expected_outcomes: Sequence[bool],
    predicted_outcomes: Sequence[bool],
) -> ClassificationMetrics:
    """Compute precision, recall, F1, accuracy, and specificity without fabricating zeros."""
    matrix = compute_confusion_matrix(expected_outcomes, predicted_outcomes)
    return classification_metrics_from_matrix(matrix)


def classification_metrics_from_matrix(
    matrix: ConfusionMatrix,
) -> ClassificationMetrics:
    """Compute classification metrics from a ConfusionMatrix, leaving undefined ratios as None."""
    undefined_reasons: list[str] = []
    total = matrix.total

    if total == 0:
        undefined_reasons.append(
            "All classification metrics are undefined because 0 labeled examples were provided."
        )
        return ClassificationMetrics(
            confusion_matrix=matrix,
            labeled_examples=0,
            precision=None,
            recall=None,
            f1_score=None,
            accuracy=None,
            specificity=None,
            undefined_reasons=undefined_reasons,
        )

    precision_denom = matrix.tp + matrix.fp
    if precision_denom > 0:
        precision: float | None = round(matrix.tp / precision_denom, 4)
    else:
        precision = None
        undefined_reasons.append("precision is undefined because TP + FP == 0.")

    recall_denom = matrix.tp + matrix.fn
    if recall_denom > 0:
        recall: float | None = round(matrix.tp / recall_denom, 4)
    else:
        recall = None
        undefined_reasons.append("recall is undefined because TP + FN == 0.")

    if precision is not None and recall is not None:
        raw_p = matrix.tp / precision_denom
        raw_r = matrix.tp / recall_denom
        if raw_p + raw_r > 0.0:
            f1_score: float | None = round(2.0 * raw_p * raw_r / (raw_p + raw_r), 4)
        else:
            f1_score = None
            undefined_reasons.append("f1_score is undefined because precision + recall == 0.")
    else:
        f1_score = None
        undefined_reasons.append(
            "f1_score is undefined because precision or recall is undefined."
        )

    accuracy = round((matrix.tp + matrix.tn) / total, 4)

    specificity_denom = matrix.tn + matrix.fp
    if specificity_denom > 0:
        specificity: float | None = round(matrix.tn / specificity_denom, 4)
    else:
        specificity = None
        undefined_reasons.append("specificity is undefined because TN + FP == 0.")

    return ClassificationMetrics(
        confusion_matrix=matrix,
        labeled_examples=total,
        precision=precision,
        recall=recall,
        f1_score=f1_score,
        accuracy=accuracy,
        specificity=specificity,
        undefined_reasons=undefined_reasons,
    )
