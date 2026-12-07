# Data of one dataset and seed for the v2 models: the loader of src/hgsdp_one_group (X, labels, split, course),
# plus the learner and course index of every enrollment.

import numpy as np

import settings  # noqa: F401  (puts src/hgsdp_one_group on the path)
from data import Hypergraph, load  # noqa: F401  (src/hgsdp_one_group/data.py, unchanged)


def load_v2(dataset, seed):
    data = load(dataset, seed)
    with np.load(data["path"]) as bundle:
        user_id = bundle["user_id"]
    # same course order as the Course hypergraph (np.unique of course_id)
    data["course_index"] = np.unique(data["course_id"], return_inverse=True)[1]
    data["user_index"] = np.unique(user_id, return_inverse=True)[1]
    data["num_courses"] = int(data["course_index"].max()) + 1
    data["num_users"] = int(data["user_index"].max()) + 1
    pairs = np.unique(np.stack([data["user_index"], data["course_index"]]), axis=1).shape[1]
    if pairs != len(user_id):
        raise ValueError(f"{dataset}: {len(user_id) - pairs} duplicate (learner, course) pairs")
    return data
