# Data of one dataset and seed for the v2 models: the loader of src/hgsdp_one_group (X, labels, split, course),
# plus the learner and course index of every enrollment, and for batch 4 the learner split and the course
# start order.

import csv

import numpy as np

import settings
from data import Hypergraph, load  # noqa: F401  (src/hgsdp_one_group/data.py, unchanged)

LEARNER_FOLDS = 10                       # StratifiedGroupKFold: folds 0–5 train, 6 validation, 7–9 test
TRAIN_FOLDS, VALIDATION_FOLDS = 6, 1


# split "enrollment": the split of the seed in the feature file (as M0).
# split "learner": every enrollment of a learner in the same split (batch 4); X is z-scored again with the
# train rows of the new split, which gives exactly the z-score of log(1 + count) on these rows (the z-score
# is affine per column).
# rewire = "course" / "user" (batch 8, rewire.py): memberships rewired with the seed; course_index, user_index and
# course_id are the rewired ones, true_course_index keeps the real course for the within-course AUC.
def load_v2(dataset, seed, split="enrollment", rewire=None):
    data = load(dataset, seed)
    with np.load(data["path"]) as bundle:
        user_id = bundle["user_id"]
    # same course order as the Course hypergraph (np.unique of course_id)
    courses, data["course_index"] = np.unique(data["course_id"], return_inverse=True)
    data["user_index"] = np.unique(user_id, return_inverse=True)[1]
    data["true_course_index"] = data["course_index"]
    data["rewire"] = rewire
    if rewire is not None:
        from rewire import rewire as rewire_memberships
        data["user_index"], data["course_index"] = rewire_memberships(data["user_index"], data["course_index"], rewire, seed)
        data["course_id"] = courses[data["course_index"]]                # the Hypergraph reads course_id
    data["num_courses"] = int(data["course_index"].max()) + 1
    data["num_users"] = int(data["user_index"].max()) + 1
    data["split_kind"] = split
    pairs = np.unique(np.stack([data["user_index"], data["course_index"]]), axis=1).shape[1]
    if pairs != len(user_id):
        raise ValueError(f"{dataset}: {len(user_id) - pairs} duplicate (learner, course) pairs")
    if split == "learner":
        learner_split(data, seed)
    return data


def learner_split(data, seed):
    from sklearn.model_selection import StratifiedGroupKFold

    labels = data["labels"].astype(np.int64)
    fold = np.empty(len(labels), dtype=np.int64)
    splitter = StratifiedGroupKFold(n_splits=LEARNER_FOLDS, shuffle=True, random_state=seed)
    for number, (_, held_out) in enumerate(splitter.split(np.zeros(len(labels)), labels, data["user_index"])):
        fold[held_out] = number
    data["train_index"] = np.flatnonzero(fold < TRAIN_FOLDS)
    data["validation_index"] = np.flatnonzero(fold == TRAIN_FOLDS)
    data["test_index"] = np.flatnonzero(fold >= TRAIN_FOLDS + VALIDATION_FOLDS)
    features = data["features"].astype(np.float64)
    mean = features[data["train_index"]].mean(axis=0)
    std = features[data["train_index"]].std(axis=0)
    std[std == 0] = 1.0                                                  # constant column -> z = 0
    data["features"] = np.ascontiguousarray((features - mean) / std, dtype=np.float32)
    users = [set(data["user_index"][data[f"{s}_index"]]) for s in ("train", "validation", "test")]
    if users[0] & users[1] or users[0] & users[2] or users[1] & users[2]:
        raise ValueError("learner split: a learner is in two splits")


# Start order of every course (a larger number starts later, equal numbers start together).
# XuetangX: start date in course_info.csv. OULAD: the presentation in the course id, e.g. AAA_2013J:
# year 2013, B starts in February, J in October.
def course_start(data):
    courses = np.unique(data["course_id"])
    if data["dataset"] == "xuetangx":
        with open(settings.XUETANGX_COURSE_INFO, encoding="utf-8") as source:
            start = {row["course_id"]: row["start"][:10] for row in csv.DictReader(source)}
        missing = [c for c in courses if not start.get(c)]
        if missing:
            raise ValueError(f"no start date for {len(missing)} courses, e.g. {missing[:3]}")
        keys = [start[c] for c in courses]                               # ISO dates sort as strings
    else:
        keys = []
        for c in courses:
            presentation = c.rsplit("_", 1)[1]                           # 2013J
            keys.append((int(presentation[:4]), {"B": 2, "J": 10}[presentation[4]]))
    order = {key: rank for rank, key in enumerate(sorted(set(keys)))}
    return np.array([order[key] for key in keys])                         # per course index


# Ordered pairs (target i, source j) of two different enrollments of the same learner: the learner context of
# i is read from its sources. causal: only sources whose course starts before or together with the course of i.
def learner_pairs(data, causal):
    user = data["user_index"]
    order = np.argsort(user, kind="stable")
    count = np.bincount(user)
    first = np.concatenate([[0], np.cumsum(count)[:-1]])                  # position of a learner's first row
    per_target = count[user]
    target = np.repeat(np.arange(len(user)), per_target)
    offset = np.arange(per_target.sum()) - np.repeat(np.cumsum(per_target) - per_target, per_target)
    source = order[first[user][target] + offset]
    keep = source != target
    if causal:
        start = course_start(data)[data["course_index"]]
        keep &= start[source] <= start[target]
    return target[keep], source[keep]
