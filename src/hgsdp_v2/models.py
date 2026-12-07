# Models of HG-SDP v2, batch 1. Every model maps the inputs of the whole dataset to one logit per enrollment.
# inputs: dict with
#   x       [N, D]  features of every enrollment
#   graph   Course hypergraph of src/hgsdp_one_group (G·Z = Dv^-1/2 H W De^-1 H^T Dv^-1/2 Z, W = I)
#   course  [N]     course index of every enrollment, user [N] learner index of every enrollment
#   num_courses, num_users
# The last Linear has a bias, as the classifier of M0 (src/hgsdp_one_group/model.py).

import torch
from torch import nn

import settings  # noqa: F401  (puts src/hgsdp_one_group on the path)
from model import HGNNBranch, MLPBranch  # noqa: E402  (src/hgsdp_one_group/model.py, unchanged)


# Mean of the rows of values in every group: [num_groups, d] (a group without rows gives 0).
def group_mean(values, index, num_groups):
    sums = torch.zeros(num_groups, values.shape[1], device=values.device).index_add_(0, index, values)
    counts = torch.zeros(num_groups, device=values.device).index_add_(0, index, torch.ones_like(index, dtype=values.dtype))
    return sums / counts.clamp(min=1).unsqueeze(1)


# M1: z = ReLU(G·(x·Θ + b)), one HGNN layer on Course -> dropout -> Linear -> logit.
# Course: d(v) = 1, so G is the course mean and every enrollment of a course gets the same logit.
class M1(nn.Module):
    def __init__(self, input_dim, s, data):
        super().__init__()
        self.hgnn = HGNNBranch(input_dim, s["hidden_dim"], s["dropout"], layers=1)
        self.dropout = nn.Dropout(s["dropout"])
        self.classifier = nn.Linear(s["hidden_dim"], 1)

    def forward(self, inputs):
        return self.classifier(self.dropout(self.hgnn(inputs["x"], inputs["graph"]))).squeeze(-1)


# C1: MLP (as the MLP branch of M0) on [x ‖ emb(course)], learned course-id embedding -> Linear.
class C1(nn.Module):
    def __init__(self, input_dim, s, data):
        super().__init__()
        self.embedding = nn.Embedding(data["num_courses"], s["course_embedding"])
        self.mlp = MLPBranch(input_dim + s["course_embedding"], s["hidden_dim"], s["dropout"], s["mlp_layers"])
        self.classifier = nn.Linear(s["hidden_dim"], 1)

    def forward(self, inputs):
        z = torch.cat([inputs["x"], self.embedding(inputs["course"])], dim=1)
        return self.classifier(self.mlp(z)).squeeze(-1)


# C2: MLP on [x ‖ mean x of the course] (mean over every enrollment of the course, features only) -> Linear.
class C2(nn.Module):
    def __init__(self, input_dim, s, data):
        super().__init__()
        self.mlp = MLPBranch(2 * input_dim, s["hidden_dim"], s["dropout"], s["mlp_layers"])
        self.classifier = nn.Linear(s["hidden_dim"], 1)
        self.course_mean = None                                          # fixed, computed at the first forward

    def forward(self, inputs):
        if self.course_mean is None:
            x, course = inputs["x"], inputs["course"]
            self.course_mean = group_mean(x, course, inputs["num_courses"])[course]
        z = torch.cat([inputs["x"], self.course_mean], dim=1)
        return self.classifier(self.mlp(z)).squeeze(-1)


# M5_base: nodes = learners, hyperedges = courses, one membership (v, e) = one enrollment, one layer:
#   h[v,e]  = x[v,e]·W0 + b0                                       pair representation
#   q_e     = mean_{u ∈ e} h[u,e]                                  course context
#   p[v,−e] = mean_{e' ∋ v, e' ≠ e} [h[v,e'] ‖ q_e']               learner context without the course e
#             (p_empty, learned, when the learner has no other course)
#   logit   = Linear(ReLU(Linear([h ‖ q_e ‖ p])) -> dropout)
# No per-learner embedding; no label of any pair is an input.
class M5Base(nn.Module):
    def __init__(self, input_dim, s, data):
        super().__init__()
        d = s["hidden_dim"]
        self.project = nn.Linear(input_dim, d)                           # W0
        self.empty = nn.Parameter(torch.zeros(2 * d))                    # p_empty
        self.head = nn.Sequential(nn.Linear(4 * d, d), nn.ReLU(), nn.Dropout(s["dropout"]), nn.Linear(d, 1))

    # h, q_e and p[v,−e] of every enrollment: [N, d], [N, d], [N, 2d].
    def context(self, inputs):
        course, user = inputs["course"], inputs["user"]
        h = self.project(inputs["x"])
        q = group_mean(h, course, inputs["num_courses"])[course]
        pair = torch.cat([h, q], dim=1)
        user_sum = torch.zeros(inputs["num_users"], pair.shape[1], device=pair.device).index_add_(0, user, pair)
        user_count = torch.zeros(inputs["num_users"], device=pair.device).index_add_(0, user, torch.ones_like(h[:, 0]))
        others = user_count[user] - 1                                    # other courses of the learner
        p = (user_sum[user] - pair) / others.clamp(min=1).unsqueeze(1)   # the sum without this enrollment
        p = torch.where((others > 0).unsqueeze(1), p, self.empty.expand_as(p))
        return h, q, p

    def forward(self, inputs):
        h, q, p = self.context(inputs)
        return self.head(torch.cat([h, q, p], dim=1)).squeeze(-1)


MODEL_CLASSES = {"m1": M1, "c1": C1, "c2": C2, "m5_base": M5Base}


def build_model(input_dim, s, data):
    return MODEL_CLASSES[s["model"]](input_dim, s, data)
