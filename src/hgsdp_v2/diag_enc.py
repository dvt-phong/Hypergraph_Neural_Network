# Diagnostics of the learner-node framework (ENC, model M5) before it is run. numpy only, no model.
# Labels: train enrollments of seed 1 only. Membership (which learner took which course) is read on every
# split, as the model sees it (features and membership are transductive, labels are not).
#   python src/hgsdp_v2/diag_enc.py
# Output: outputs/hgsdp_v2/tables/diag_enc.csv (one row per dataset and quantity)
#   1  share of train enrollments whose learner has ≥ 2 enrollments (any split / train only)
#   2  P(drop) over train, and P(drop this course | the learner dropped ≥ 1 other train course),
#      P(drop this course | the learner completed every other train course)
#   3  share of learners with ≥ 2 train enrollments whose train outcomes are mixed (≥ 1 drop and ≥ 1 completion)
#   4  duplicate (learner, course) pairs, every split
#   5  OULAD only: share of train enrollments whose learner has another enrollment on the same module
#      (another presentation, e.g. AAA_2013J and AAA_2014J: a retake)

import csv
import sys

import numpy as np

import settings

SEED = 1


def rows_of(dataset):
    info = settings.DATASETS[dataset]
    with np.load(info["dir"] / info["file"].format(seed=SEED)) as bundle:
        user = np.unique(bundle["user_id"], return_inverse=True)[1]
        course = bundle["course_id"]
        label = bundle["label"].astype(np.int64)
        train = bundle["split"] == "train"
    rows = []

    def add(item, quantity, value, note=""):
        rows.append({"dataset": dataset, "item": item, "quantity": quantity, "value": value, "note": note})

    # 1. learners with ≥ 2 enrollments
    count_all = np.bincount(user)                                        # enrollments per learner, any split
    count_train = np.bincount(user[train], minlength=len(count_all))     # train enrollments per learner
    add(1, "train enrollments of learners with >=2 enrollments (any split)",
        f"{(count_all[user[train]] >= 2).mean():.4f}", "context M5 can use")
    add(1, "train enrollments of learners with >=2 train enrollments",
        f"{(count_train[user[train]] >= 2).mean():.4f}")

    # 2. P(drop this course | other train courses of the learner), train enrollments only
    drops_train = np.bincount(user[train], weights=label[train], minlength=len(count_all))
    tu, ty = user[train], label[train]
    other_count = count_train[tu] - 1                                    # other train enrollments
    other_drops = drops_train[tu] - ty                                   # drops among them
    add(2, "P(drop), train", f"{ty.mean():.4f}", f"n={len(ty)}")
    has_other = other_count >= 1
    add(2, "P(drop), train enrollments with >=1 other train enrollment", f"{ty[has_other].mean():.4f}",
        f"n={has_other.sum()}")
    dropped_other = has_other & (other_drops >= 1)
    add(2, "P(drop | dropped >=1 other train course)", f"{ty[dropped_other].mean():.4f}",
        f"n={dropped_other.sum()}")
    completed_others = has_other & (other_drops == 0)
    add(2, "P(drop | completed every other train course)", f"{ty[completed_others].mean():.4f}",
        f"n={completed_others.sum()}")

    # 3. mixed outcomes among learners with ≥ 2 train enrollments
    many = count_train >= 2
    mixed = many & (drops_train >= 1) & (drops_train <= count_train - 1)
    add(3, "learners with >=2 train enrollments", f"{many.sum()}")
    add(3, "share with mixed outcomes (>=1 drop and >=1 completion)", f"{mixed.sum() / max(many.sum(), 1):.4f}")
    add(3, "share dropping every train course", f"{(many & (drops_train == count_train)).sum() / max(many.sum(), 1):.4f}")

    # 4. duplicate (learner, course) pairs
    course_index = np.unique(course, return_inverse=True)[1]
    pairs = np.unique(np.stack([user, course_index]), axis=1).shape[1]
    add(4, "duplicate (learner, course) pairs", f"{len(user) - pairs}", f"of {len(user)} enrollments")

    # 5. OULAD: another enrollment of the same learner on the same module (another presentation)
    if dataset == "oulad":
        module = np.unique(np.char.partition(course.astype(str), "_")[:, 0], return_inverse=True)[1]
        user_module = user * (module.max() + 1) + module
        same_module = np.bincount(user_module)[user_module] >= 2
        add(5, "train enrollments of learners with another enrollment on the same module",
            f"{same_module[train].mean():.4f}", "retake of a module (another presentation)")
        add(5, "same, among train enrollments of learners with >=2 enrollments",
            f"{same_module[train & (count_all[user] >= 2)].mean():.4f}")
    return rows


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for dataset in settings.DATASETS:
        rows += rows_of(dataset)
    path = settings.OUTPUTS / "tables" / "diag_enc.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ("dataset", "item", "quantity", "value", "note")
    with open(path, "w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['dataset']:9} {row['item']}  {row['quantity']:75} {row['value']:>8}  {row['note']}")
    print(f"Wrote {path}")
