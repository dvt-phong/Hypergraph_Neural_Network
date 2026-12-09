# Hyperedge rewiring (advisor's list 2026-12-09, task 4): does the real learner–course structure carry information?
# One enrollment = one membership (learner v, course e) with its features x and label y. A rewiring keeps x and y on
# the row and moves one end of the membership, so the size of every course and the number of courses of every
# learner stay as they are (degree-preserving bipartite rewiring):
#   "course"  every enrollment keeps its learner and gets the course of another enrollment (permutation of the
#             course column): the course context q_e becomes random
#   "user"    every enrollment keeps its course and gets the learner of another enrollment (permutation of the
#             learner column): the learner context p[v,−e] becomes random
# A permutation can give one learner the same course twice; such rows are swapped with random rows until every
# (learner, course) pair is unique again (M5_base needs one membership per pair). numpy only.
#   python src/hgsdp_v2/rewire.py      self-test on the XuetangX features of seed 1

import numpy as np

KINDS = ("course", "user")


def pair_codes(user, course, num_courses):
    return user.astype(np.int64) * num_courses + course


# Rewired (user, course) index arrays. seed: the rewiring seed (the training seed of the run, so each of the 5
# seeds sees another rewiring).
def rewire(user, course, kind, seed):
    if kind not in KINDS:
        raise ValueError(f"rewire kind {kind}, choose from {KINDS}")
    rng = np.random.default_rng(10_000 + seed)
    user, course = user.copy(), course.copy()
    moved = course if kind == "course" else user
    moved[:] = moved[rng.permutation(len(moved))]
    num_courses = int(course.max()) + 1
    for _ in range(100):
        codes = pair_codes(user, course, num_courses)
        order = np.argsort(codes, kind="stable")
        repeated = np.zeros(len(codes), dtype=bool)
        repeated[order[1:]] = codes[order[1:]] == codes[order[:-1]]       # every copy after the first one
        bad = np.flatnonzero(repeated)
        if len(bad) == 0:
            return user, course
        seen = set(codes.tolist())
        for i in bad:
            for _ in range(1000):
                j = int(rng.integers(len(moved)))
                if moved[i] == moved[j]:
                    continue
                # pairs after swapping the moved ends of i and j
                if kind == "course":
                    new_i, new_j = pair_codes(user[i], course[j], num_courses), pair_codes(user[j], course[i], num_courses)
                else:
                    new_i, new_j = pair_codes(user[j], course[i], num_courses), pair_codes(user[i], course[j], num_courses)
                if new_i in seen or new_j in seen or new_i == new_j:
                    continue
                old_j = pair_codes(user[j], course[j], num_courses)
                seen.discard(old_j)                                       # i's old pair is still held by its twin
                seen.update((int(new_i), int(new_j)))
                moved[i], moved[j] = moved[j], moved[i]
                break
    raise RuntimeError("rewire: duplicate (learner, course) pairs left after 100 rounds")


# Share of enrollments whose course (or learner) changed, and the checks of the self-test.
def check(user, course, new_user, new_course):
    assert np.array_equal(np.bincount(course, minlength=course.max() + 1),
                          np.bincount(new_course, minlength=course.max() + 1)), "course sizes changed"
    assert np.array_equal(np.bincount(user, minlength=user.max() + 1),
                          np.bincount(new_user, minlength=user.max() + 1)), "learner degrees changed"
    codes = pair_codes(new_user, new_course, int(course.max()) + 1)
    assert len(np.unique(codes)) == len(codes), "duplicate (learner, course) pairs"
    return float(np.mean(new_course != course)), float(np.mean(new_user != user))


if __name__ == "__main__":
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "data" / "processed" / "simple" / "x59_s1.npz"
    with np.load(path) as bundle:
        user = np.unique(bundle["user_id"], return_inverse=True)[1]
        course = np.unique(bundle["course_id"], return_inverse=True)[1]
        label = bundle["label"]
    for kind in KINDS:
        for seed in (1, 11):
            new_user, new_course = rewire(user, course, kind, seed)
            course_changed, user_changed = check(user, course, new_user, new_course)
            # how much course identity still tells about the label: spread of course dropout rates
            rate = np.bincount(new_course, weights=label) / np.bincount(new_course)
            print(f"{kind} seed {seed}: course changed {course_changed:.3f}, learner changed {user_changed:.3f}, "
                  f"std of course dropout rate {rate.std():.4f} (real {(np.bincount(course, weights=label) / np.bincount(course)).std():.4f})")
