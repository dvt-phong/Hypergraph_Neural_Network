# Metrics of one set of predictions (numpy only, also used by summarize.py on the saved predictions):
#   AUC, AUPR (average precision), precision / recall / F1 of the dropout class at the threshold,
#   within-course AUC (rule of src/hgsdp_one_group/within_course.py: courses with ≥ 30 nodes and both classes,
#   mean weighted by the number of nodes), n_unique_prob (distinct probabilities rounded to 6 digits).

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

import settings  # noqa: F401  (puts src/hgsdp_one_group on the path)
from within_course import MIN_TEST_NODES  # noqa: E402  (src/hgsdp_one_group/within_course.py)


def within_course_auc(labels, probabilities, courses):
    aucs, weights = [], []
    for course in np.unique(courses):
        inside = courses == course
        if inside.sum() >= MIN_TEST_NODES and 0 < labels[inside].mean() < 1:
            aucs.append(roc_auc_score(labels[inside], probabilities[inside]))
            weights.append(inside.sum())
    return float(np.average(aucs, weights=weights)) if aucs else float("nan")


def all_metrics(labels, probabilities, courses, threshold=0.5):
    predicted = probabilities >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predicted, labels=[1], zero_division=0)
    return {"auc": float(roc_auc_score(labels, probabilities)),
            "aupr": float(average_precision_score(labels, probabilities)),
            "precision": float(precision[0]), "recall": float(recall[0]), "f1": float(f1[0]),
            "within_course_auc": within_course_auc(labels, probabilities, courses),
            "n_unique_prob": int(len(np.unique(np.round(probabilities, 6))))}
