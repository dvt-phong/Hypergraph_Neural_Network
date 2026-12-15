import torch
from torch import nn


def group_sum(values, group):
    # sum_g = Σ_{i∈g} values_i
    num_groups = int(group.max()) + 1
    total = torch.zeros(num_groups, values.shape[1], device=values.device)
    return total.index_add(0, group, values)


def group_mean(values, group):
    # mean_g = (1/|g|) · Σ_{i∈g} values_i
    size = torch.bincount(group).unsqueeze(1)
    return group_sum(values, group) / size


class HGSDP(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        # W0, b0: D -> d
        self.encoder = nn.Linear(input_dim, hidden_dim)

        # p_empty: học được, dùng khi người học chỉ có 1 khóa, [2d]
        self.p_empty = nn.Parameter(torch.zeros(2 * hidden_dim))

        # W1, b1: 4d -> d, rồi W2, b2: d -> 1
        self.head = nn.Sequential(
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, course, user):
        # h = x·W0 + b0, [N, d]
        h = self.encoder(x)

        # q_e = (1/|e|) · Σ_{u∈e} h_u, [N, d]
        q = group_mean(h, course)[course]

        # r = [h ‖ q_e], [N, 2d]
        r = torch.cat([h, q], dim=1)

        # s_v = Σ_{e'∋v} r_{v,e'}, [N, 2d]
        s = group_sum(r, user)[user]

        # n_v = số khóa học của người học v, [N, 1]
        n = torch.bincount(user)[user].unsqueeze(1)

        # p = (s_v − r) / (n_v − 1), trung bình các khóa khác của v, [N, 2d]
        p = (s - r) / (n - 1).clamp(min=1)

        # n_v = 1  ->  p = p_empty
        p = torch.where(n > 1, p, self.p_empty)

        # z = [h ‖ q_e ‖ p], [N, 4d]
        z = torch.cat([h, q, p], dim=1)

        # logit = W2 · Dropout(ReLU(W1·z + b1)) + b2, [N]
        return self.head(z).squeeze(-1)


class HGSDPNoLearner(nn.Module):
    # Ablation: bỏ learner context p, chỉ giữ z = [h ‖ q_e]
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        # W0, b0: D -> d
        self.encoder = nn.Linear(input_dim, hidden_dim)

        # W1, b1: 2d -> d, rồi W2, b2: d -> 1
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, course, user):
        # h = x·W0 + b0, [N, d]
        h = self.encoder(x)

        # q_e = (1/|e|) · Σ_{u∈e} h_u, [N, d]
        q = group_mean(h, course)[course]

        # z = [h ‖ q_e], [N, 2d]
        z = torch.cat([h, q], dim=1)

        # logit = W2 · Dropout(ReLU(W1·z + b1)) + b2, [N]
        return self.head(z).squeeze(-1)


class HGSDPNoCourse(nn.Module):
    # Ablation: bỏ course context ở mọi chỗ (không có q_e, không có q_e'), z = [h ‖ p]
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        # W0, b0: D -> d
        self.encoder = nn.Linear(input_dim, hidden_dim)

        # p_empty: học được, dùng khi người học chỉ có 1 khóa, [d]
        self.p_empty = nn.Parameter(torch.zeros(hidden_dim))

        # W1, b1: 2d -> d, rồi W2, b2: d -> 1
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, course, user):
        # h = x·W0 + b0, [N, d]
        h = self.encoder(x)

        # s_v = Σ_{e'∋v} h_{v,e'}, [N, d]
        s = group_sum(h, user)[user]

        # n_v = số khóa học của người học v, [N, 1]
        n = torch.bincount(user)[user].unsqueeze(1)

        # p = (s_v − h) / (n_v − 1), trung bình h ở các khóa khác của v, [N, d]
        p = (s - h) / (n - 1).clamp(min=1)

        # n_v = 1  ->  p = p_empty
        p = torch.where(n > 1, p, self.p_empty)

        # z = [h ‖ p], [N, 2d]
        z = torch.cat([h, p], dim=1)

        # logit = W2 · Dropout(ReLU(W1·z + b1)) + b2, [N]
        return self.head(z).squeeze(-1)
