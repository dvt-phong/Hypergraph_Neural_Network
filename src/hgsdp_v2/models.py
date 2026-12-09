# Models of HG-SDP v2. Every model maps the inputs of the whole dataset to one logit per enrollment.
# inputs: dict with
#   x       [N, D]  features of every enrollment
#   graph   Course hypergraph of src/hgsdp_one_group (G·Z = Dv^-1/2 H W De^-1 H^T Dv^-1/2 Z, W = I)
#   course  [N]     course index of every enrollment, user [N] learner index of every enrollment
#   num_courses, num_users
#   pair_target, pair_source [P]  (M5 with attention, causal M5) enrollments of the same learner: the
#                                  learner context of pair_target is read from pair_source
# The last Linear has a bias, as the classifier of M0 (src/hgsdp_one_group/model.py).
# Contrastive learning (cl_lambda > 0): the model keeps the representation z of its last forward in
# self.embedding; cl_embedding(index) = L2-normalised g(z) of these enrollments, g = Linear(· -> 64).

import torch
from torch import nn
from torch.nn import functional as F

import settings  # noqa: F401  (puts src/hgsdp_one_group on the path)
import config as one_group_config  # noqa: E402  (src/hgsdp_one_group/config.py)
from model import HGSDP, HGNNBranch, MLPBranch  # noqa: E402  (src/hgsdp_one_group/model.py, unchanged)


# Mean of the rows of values in every group: [num_groups, d] (a group without rows gives 0).
def group_mean(values, index, num_groups):
    sums = torch.zeros(num_groups, values.shape[1], device=values.device).index_add_(0, index, values)
    counts = torch.zeros(num_groups, device=values.device).index_add_(0, index, torch.ones_like(index, dtype=values.dtype))
    return sums / counts.clamp(min=1).unsqueeze(1)


# Softmax of scores [M, K] inside every group of rows (index [M] -> group), column by column.
# Same as torch_geometric.utils.softmax(src, index, num_nodes=num_groups, dim=0), in plain torch.
def segment_softmax(scores, index, num_groups):
    expanded = index.unsqueeze(1).expand_as(scores)
    maxes = torch.full((num_groups, scores.shape[1]), float("-inf"), device=scores.device, dtype=scores.dtype)
    maxes = maxes.scatter_reduce(0, expanded, scores.detach(), reduce="amax", include_self=True)
    exp = (scores - maxes[index]).exp()
    sums = torch.zeros(num_groups, scores.shape[1], device=scores.device, dtype=scores.dtype).index_add_(0, index, exp)
    return exp / sums[index]


class Contrastive(nn.Module):
    def add_projection(self, dim, s):
        self.embedding = None
        self.projection = nn.Linear(dim, s["cl_projection"]) if s["cl_lambda"] > 0 else None

    def cl_embedding(self, index):
        return F.normalize(self.projection(self.embedding[index]), dim=1)


# M1: z = ReLU(G·(x·Θ + b)), one HGNN layer on Course -> dropout -> Linear -> logit.
# Course: d(v) = 1, so G is the course mean and every enrollment of a course gets the same logit.
# M3 = M1 + SupCon on z.
class M1(Contrastive):
    def __init__(self, input_dim, s, data):
        super().__init__()
        self.hgnn = HGNNBranch(input_dim, s["hidden_dim"], s["dropout"], layers=1)
        self.dropout = nn.Dropout(s["dropout"])
        self.classifier = nn.Linear(s["hidden_dim"], 1)
        self.add_projection(s["hidden_dim"], s)

    def forward(self, inputs):
        z = self.hgnn(inputs["x"], inputs["graph"])
        self.embedding = z
        return self.classifier(self.dropout(z)).squeeze(-1)


# Receiver-side prototype attention, one layer, K prototypes per course, d = attention_dim:
#   1. enrollment -> course: K seeds S [K, d] shared by every course,
#      a[u,k] = softmax_{u ∈ course c}(S_k·(x_u W_K) / √d),  P[c,k] = Σ_u a[u,k]·(x_u W_V)
#   2. course -> enrollment: b[v,k] = softmax_k((x_v W_Q)·P[c(v),k] / √d),  h_v = Σ_k b[v,k]·P[c(v),k]
# A loop over k, so no [N, K, d] tensor is built.
class PrototypeAttention(nn.Module):
    def __init__(self, input_dim, d, prototypes):
        super().__init__()
        self.d = d
        self.seeds = nn.Parameter(torch.empty(prototypes, d))
        nn.init.xavier_uniform_(self.seeds)
        self.key = nn.Linear(input_dim, d, bias=False)
        self.value = nn.Linear(input_dim, d, bias=False)
        self.query = nn.Linear(input_dim, d, bias=False)

    # h [N, d] and b [N, K]
    def forward(self, x, course, num_courses):
        scale = self.d ** -0.5
        key, value, query = self.key(x), self.value(x), self.query(x)
        a = segment_softmax(key @ self.seeds.T * scale, course, num_courses)          # [N, K]
        prototypes, logits = [], []
        for k in range(self.seeds.shape[0]):
            P_k = torch.zeros(num_courses, self.d, device=x.device).index_add_(0, course, a[:, k:k + 1] * value)
            P_node = P_k[course]                                                       # P[c(v), k], [N, d]
            prototypes.append(P_node)
            logits.append((query * P_node).sum(dim=1) * scale)
        b = torch.softmax(torch.stack(logits, dim=1), dim=1)                           # [N, K]
        h = sum(b[:, k:k + 1] * P_node for k, P_node in enumerate(prototypes))
        return h, b


# M2: h = prototype attention (above), z = ReLU(h·Θ + c) -> dropout -> Linear -> logit.
# M4 = M2 + SupCon on z. self.b: b of the last forward [N, K] (no gradient).
class M2(Contrastive):
    def __init__(self, input_dim, s, data):
        super().__init__()
        self.attention = PrototypeAttention(input_dim, s["attention_dim"], s["prototypes"])
        self.theta = nn.Linear(s["attention_dim"], s["hidden_dim"])
        self.dropout = nn.Dropout(s["dropout"])
        self.classifier = nn.Linear(s["hidden_dim"], 1)
        self.add_projection(s["hidden_dim"], s)
        self.b = None

    def forward(self, inputs):
        h, b = self.attention(inputs["x"], inputs["course"], inputs["num_courses"])
        self.b = b.detach()
        z = torch.relu(self.theta(h))
        self.embedding = z
        return self.classifier(self.dropout(z)).squeeze(-1)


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


# Mean of values [N, d] over the learner's other enrollments, and alone [N, 1] (no other enrollment): the mean
# is 0 there. causal: only the other enrollments whose course starts before or with this one (pair list).
def other_courses_mean(values, inputs, causal):
    n = len(values)
    if causal:
        target, source = inputs["pair_target"], inputs["pair_source"]
        sums = torch.zeros_like(values).index_add_(0, target, values[source])
        count = torch.zeros(n, device=values.device).index_add_(0, target, torch.ones_like(target, dtype=values.dtype))
    else:
        user = inputs["user"]
        user_sum = torch.zeros(inputs["num_users"], values.shape[1], device=values.device).index_add_(0, user, values)
        count = torch.zeros(inputs["num_users"], device=values.device).index_add_(0, user, torch.ones_like(values[:, 0]))[user] - 1
        sums = user_sum[user] - values
    alone = (count == 0).unsqueeze(1)
    mean = sums / count.clamp(min=1).unsqueeze(1)
    return torch.where(alone, torch.zeros_like(mean), mean), alone


# C3: MLP on [x ‖ mean x of the course ‖ mean x of the learner's other courses ‖ flag] -> Linear.
# A learner with one course: the third part is 0 (the train mean, X is z-scored) and flag = 1.
# causal (C3_causal): "other courses" as M5_base_causal, only those starting before or with this one.
class C3(nn.Module):
    def __init__(self, input_dim, s, data):
        super().__init__()
        self.causal = s["causal"]
        self.mlp = MLPBranch(3 * input_dim + 1, s["hidden_dim"], s["dropout"], s["mlp_layers"])
        self.classifier = nn.Linear(s["hidden_dim"], 1)
        self.fixed = None                                                # fixed, computed at the first forward

    # [mean x of the course ‖ mean x of the other courses ‖ flag], [N, 2D + 1]
    def features(self, inputs):
        x = inputs["x"]
        course, user = inputs["course"], inputs["user"]
        course_mean = group_mean(x, course, inputs["num_courses"])[course]
        if self.causal:
            other_mean, alone = other_courses_mean(x, inputs, causal=True)
        else:
            user_sum = torch.zeros(inputs["num_users"], x.shape[1], device=x.device).index_add_(0, user, x)
            others = torch.zeros(inputs["num_users"], device=x.device).index_add_(0, user, torch.ones_like(x[:, 0]))[user] - 1
            other_mean = (user_sum[user] - x) / others.clamp(min=1).unsqueeze(1)
            alone = (others == 0).unsqueeze(1)
            other_mean = torch.where(alone, torch.zeros_like(other_mean), other_mean)
        return torch.cat([course_mean, other_mean, alone.float()], dim=1)

    def forward(self, inputs):
        x = inputs["x"]
        if self.fixed is None:
            self.fixed = self.features(inputs)
        return self.classifier(self.mlp(torch.cat([x, self.fixed], dim=1))).squeeze(-1)


# C4: the MLP that M5_base equals as a function class (linear encoder: a mean of x·W0 + b0 is the mean of x
# times W0 plus b0). Input [x ‖ x̄_e ‖ x̄_{v,−e} ‖ x̃_{v,−e} ‖ flag]:
#   x̄_e      mean x of the course, the enrollment itself included (as q_e)
#   x̄_{v,−e} mean x of the learner's other courses (course e left out)
#   x̃_{v,−e} mean over the learner's other courses e' of x̄_e'   (dropped in C4_nox)
#   flag      1 if the learner has no other course (then both learner blocks are 0; M5_base uses p_empty)
#   s_e       (use_std, C4_std) std of x in the course, the enrollment itself included (task 11 of 2026-12-09):
#             a second moment of the course, which no linear encoder + mean can give
# Head exactly as M5_base: Linear -> ReLU -> Dropout -> Linear.
class C4(nn.Module):
    def __init__(self, input_dim, s, data):
        super().__init__()
        self.use_xtilde = s["use_xtilde"]
        self.use_std = s["use_std"]
        blocks = (4 if self.use_xtilde else 3) + (1 if self.use_std else 0)
        d = s["hidden_dim"]
        self.head = nn.Sequential(nn.Linear(blocks * input_dim + 1, d), nn.ReLU(), nn.Dropout(s["dropout"]), nn.Linear(d, 1))
        self.fixed = None                                                # fixed, computed at the first forward

    # [x̄_e ‖ x̄_{v,−e} ‖ (x̃_{v,−e}) ‖ flag]
    def features(self, inputs):
        x = inputs["x"]
        course_mean = group_mean(x, inputs["course"], inputs["num_courses"])[inputs["course"]]
        other_mean, alone = other_courses_mean(x, inputs, causal=False)
        parts = [course_mean, other_mean]
        if self.use_xtilde:
            parts.append(other_courses_mean(course_mean, inputs, causal=False)[0])
        if self.use_std:
            square_mean = group_mean(x * x, inputs["course"], inputs["num_courses"])[inputs["course"]]
            parts.append((square_mean - course_mean ** 2).clamp(min=0).sqrt())   # population std (ddof 0)
        return torch.cat(parts + [alone.float()], dim=1)

    def forward(self, inputs):
        if self.fixed is None:
            self.fixed = self.features(inputs)
        return self.head(torch.cat([inputs["x"], self.fixed], dim=1)).squeeze(-1)


# M5_base: nodes = learners, hyperedges = courses, one membership (v, e) = one enrollment, one layer:
#   h[v,e]  = x[v,e]·W0 + b0                                       pair representation
#   q_e     = mean_{u ∈ e} h[u,e]                                  course context
#   p[v,−e] = mean_{e' ∋ v, e' ≠ e} [h[v,e'] ‖ q_e']               learner context without the course e
#             (p_empty, learned, when the learner has no other course)
#   logit   = Linear(ReLU(Linear([h ‖ q_e ‖ p])) -> dropout)
# causal: e' only among the courses that start before or with e (pair list of the inputs).
# encoder_relu (M5_relu): h[v,e] = ReLU(x[v,e]·W0 + b0), so the means of h are no longer functions of the means of x.
# Ablation (batch 6): use_course = False drops q_e from z; use_learner = False drops p[v,−e] from z;
# learner_q = False makes p[v,−e] the mean of h[v,e'] alone (no q_e'). M5_base_noQ sets both use_course and
# learner_q to False, so no course aggregation is left anywhere.
# No per-learner embedding; no label of any pair is an input.
class M5Base(Contrastive):
    def __init__(self, input_dim, s, data):
        super().__init__()
        d = s["hidden_dim"]
        self.causal = s["causal"]
        self.encoder_relu = s["encoder_relu"]
        self.project = nn.Linear(input_dim, d)                           # W0
        self.use_course = s["use_course"]
        self.use_learner = s["use_learner"]
        self.learner_q = s["learner_q"]
        pair_dim = 2 * d if self.learner_q else d
        self.empty = nn.Parameter(torch.zeros(pair_dim))                 # p_empty
        z_dim = d + (d if self.use_course else 0) + (pair_dim if self.use_learner else 0)
        self.head = nn.Sequential(nn.Linear(z_dim, d), nn.ReLU(), nn.Dropout(s["dropout"]), nn.Linear(d, 1))

    # what p[v,−e] averages over the other courses e': [h[v,e'] ‖ q_e'], or h[v,e'] alone (learner_q = False)
    def pair_of(self, h, q):
        return torch.cat([h, q], dim=1) if self.learner_q else h

    def course_and_pair(self, inputs):
        course = inputs["course"]
        h = self.project(inputs["x"])
        if self.encoder_relu:
            h = torch.relu(h)
        q = group_mean(h, course, inputs["num_courses"])[course]
        return h, q, self.pair_of(h, q)

    # p[v,−e] from the weights of the pairs (target, source); a target without a source gets p_empty.
    def from_pairs(self, pair, weight, inputs):
        target, source = inputs["pair_target"], inputs["pair_source"]
        p = torch.zeros_like(pair).index_add_(0, target, weight.unsqueeze(1) * pair[source])
        has = torch.zeros(len(pair), device=pair.device).index_add_(0, target, torch.ones_like(weight)) > 0
        return torch.where(has.unsqueeze(1), p, self.empty.expand_as(p))

    # h, q_e and p[v,−e] of every enrollment: [N, d], [N, d], [N, 2d].
    def context(self, inputs):
        h, q, pair = self.course_and_pair(inputs)
        if self.causal:
            target = inputs["pair_target"]
            count = torch.zeros(len(pair), device=pair.device).index_add_(0, target, torch.ones_like(target, dtype=pair.dtype))
            return h, q, self.from_pairs(pair, 1.0 / count[target], inputs)
        user = inputs["user"]
        user_sum = torch.zeros(inputs["num_users"], pair.shape[1], device=pair.device).index_add_(0, user, pair)
        user_count = torch.zeros(inputs["num_users"], device=pair.device).index_add_(0, user, torch.ones_like(h[:, 0]))
        others = user_count[user] - 1                                    # other courses of the learner
        p = (user_sum[user] - pair) / others.clamp(min=1).unsqueeze(1)   # the sum without this enrollment
        p = torch.where((others > 0).unsqueeze(1), p, self.empty.expand_as(p))
        return h, q, p

    def forward(self, inputs):
        h, q, p = self.context(inputs)
        z = torch.cat([h] + ([q] if self.use_course else []) + ([p] if self.use_learner else []), dim=1)
        self.embedding = z
        return self.head(z).squeeze(-1)


# M5: M5_base with attention over the learner's other courses (d = attention_dim):
#   β[v,e'] = softmax_{e' ≠ e}((h[v,e] W_Q)·([h[v,e'] ‖ q_e'] W_K) / √d),  p[v,−e] = Σ_e' β[v,e']·[h[v,e'] ‖ q_e']
# + SupCon on z = [h ‖ q_e ‖ p] (batches half by course, half by learner, see contrastive.py).
class M5(M5Base):
    def __init__(self, input_dim, s, data):
        super().__init__(input_dim, s, data)
        d = s["hidden_dim"]
        self.d = s["attention_dim"]
        self.query = nn.Linear(d, self.d, bias=False)                    # W_Q
        self.key = nn.Linear(2 * d, self.d, bias=False)                  # W_K
        self.add_projection(4 * d, s)

    def weights(self, h, pair, inputs):
        target, source = inputs["pair_target"], inputs["pair_source"]
        scores = (self.query(h)[target] * self.key(pair)[source]).sum(dim=1) * self.d ** -0.5
        return segment_softmax(scores.unsqueeze(1), target, len(h)).squeeze(1)

    def context(self, inputs):
        h, q, pair = self.course_and_pair(inputs)
        return h, q, self.from_pairs(pair, self.weights(h, pair, inputs), inputs)


# M0 of src/hgsdp_one_group (config full: HGNN 2 layers + MLP 2 layers), for the learner split only.
class M0(nn.Module):
    def __init__(self, input_dim, s, data):
        super().__init__()
        self.net = HGSDP(input_dim, one_group_config.settings_of("full"))

    def forward(self, inputs):
        return self.net(inputs["x"], inputs["graph"])


MODEL_CLASSES = {"m0": M0, "m1": M1, "m2": M2, "c1": C1, "c2": C2, "c3": C3, "c4": C4, "m5_base": M5Base, "m5": M5}


def build_model(input_dim, s, data):
    return MODEL_CLASSES[s["model"]](input_dim, s, data)
