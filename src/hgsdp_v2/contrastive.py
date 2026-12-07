# Supervised contrastive loss (SupCon, Khosla et al. 2020) and its batches, train enrollments only.
#   L_SupCon = mean over anchors i with ≥ 1 positive of  −1/|P(i)| Σ_{p ∈ P(i)} log( exp(z_i·z_p/τ) / Σ_{a ≠ i} exp(z_i·z_a/τ) )
#   P(i): the other enrollments of the batch with the label of i. z: L2-normalised projections.
# Batches (one per epoch, after the full-batch forward):
#   "course" (M3, M4): k courses (min(cl_courses, courses with train enrollments): XuetangX 32, OULAD all 22),
#       up to cl_per_course train enrollments each, half of each label when possible.
#   "course_learner" (M5): half of the courses above, plus learners with ≥ 2 train enrollments (all their train
#       enrollments) until the learner part is as large as the course part. Hard negatives come from both:
#       same course, other label; same learner, other course, other label.

import numpy as np
import torch


def supcon(embedding, labels, tau):
    n = len(labels)
    self_mask = torch.eye(n, dtype=torch.bool, device=embedding.device)
    similarity = (embedding @ embedding.T / tau).masked_fill(self_mask, float("-inf"))
    log_prob = similarity - torch.logsumexp(similarity, dim=1, keepdim=True)
    positive = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~self_mask
    positive_count = positive.sum(dim=1)
    valid = positive_count > 0
    loss = -log_prob.masked_fill(~positive, 0.0).sum(dim=1)[valid] / positive_count[valid]
    return loss.mean()


class Batches:
    def __init__(self, data, s, seed, mode):
        self.rng = np.random.default_rng(seed)                           # own generator: torch RNG untouched
        self.mode = mode
        self.per_course = s["cl_per_course"]
        train = data["train_index"]
        labels = data["labels"][train].astype(np.int64)
        course = data["course_index"][train]
        self.pools = {}                                                  # course -> (label-0 nodes, label-1 nodes)
        for c in np.unique(course):
            inside = course == c
            self.pools[c] = (train[inside & (labels == 0)], train[inside & (labels == 1)])
        self.courses = np.array(sorted(self.pools))
        self.k = min(s["cl_courses"], len(self.courses))
        if mode == "course_learner":
            self.k = max(1, self.k // 2)
            user = data["user_index"][train]
            order = np.argsort(user, kind="stable")
            users, first, counts = np.unique(user[order], return_index=True, return_counts=True)
            self.learners = [train[order[f:f + c]] for f, c in zip(first, counts) if c >= 2]

    def course_part(self):
        nodes = []
        for c in self.rng.choice(self.courses, self.k, replace=False):
            negatives, positives = self.pools[c]
            half = self.per_course // 2
            take_pos = min(half, len(positives))
            take_neg = min(self.per_course - take_pos, len(negatives))   # a short label is filled by the other
            take_pos = min(self.per_course - take_neg, len(positives))
            nodes.append(self.rng.choice(negatives, take_neg, replace=False))
            nodes.append(self.rng.choice(positives, take_pos, replace=False))
        return np.concatenate(nodes)

    def sample(self):
        nodes = self.course_part()
        if self.mode == "course_learner" and self.learners:
            target = len(nodes)
            learner_nodes, total = [], 0
            for i in self.rng.permutation(len(self.learners)):
                learner_nodes.append(self.learners[i])
                total += len(self.learners[i])
                if total >= target:
                    break
            nodes = np.concatenate([nodes] + learner_nodes)
        return np.unique(nodes)
