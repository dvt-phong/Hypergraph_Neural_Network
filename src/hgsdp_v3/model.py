import torch
from torch import nn

from data import course_start


def group_sum(values, group):
    # sum_g = Σ_{i∈g} values_i
    num_groups = int(group.max()) + 1
    total = torch.zeros(num_groups, values.shape[1], dtype=values.dtype, device=values.device)
    return total.index_add(0, group, values)


def group_mean(values, group):
    # mean_g = (1/|g|) · Σ_{i∈g} values_i
    size = torch.bincount(group).unsqueeze(1)
    return group_sum(values, group) / size


def group_max(values, group):
    # max_g = max_{i∈g} values_i
    num_groups = int(group.max()) + 1
    top = torch.full((num_groups, values.shape[1]), float("-inf"), device=values.device)
    return top.scatter_reduce(0, group.unsqueeze(1).expand_as(values), values, reduce="amax")


def attention_pool(values, score, group):
    # w_i = exp(s_i − max_{j∈g} s_j), trừ max để không tràn số, softmax không đổi, [N, 1]
    w = torch.exp(score - group_max(score, group).detach()[group])

    # α_i = w_i / Σ_{j∈g} w_j,  pool_g = Σ_{i∈g} α_i · values_i, [N, D]
    return (group_sum(w * values, group) / group_sum(w, group))[group]


def attention_pool_others(values, score, group):
    # w_i = exp(s_i − max_{j∈g} s_j), tính bằng float64 vì bên dưới có phép trừ hai số gần bằng nhau, [N, 1]
    w = torch.exp(score - group_max(score, group).detach()[group]).double()
    values = values.double()

    # Σ_{j∈g, j≠i} w_j · values_j = Σ_{j∈g} w_j · values_j − w_i · values_i, [N, D]
    top = group_sum(w * values, group)[group] - w * values

    # Σ_{j∈g, j≠i} w_j, [N, 1]
    bottom = group_sum(w, group)[group] - w

    # nhóm chỉ có 1 phần tử: bottom = 0, đặt bằng 1 để pool = 0 (sau đó được thay bằng p_empty)
    bottom = torch.where(bottom > 0, bottom, 1.0)

    # pool_i = Σ_{j≠i} β_j · values_j,  β_j = w_j / Σ_{k∈g, k≠i} w_k, [N, D]
    return (top / bottom).float()



def sum_started_before(values, user, start):
    # Σ_{j∈v, start_j ≤ start_i} values_j cho mỗi lượt đăng ký i của người học v, kể cả chính i, [N, D]
    # mỗi cặp (người học, mốc bắt đầu) một số: key = user·S + start, đánh lại 0, 1, 2, … theo thứ tự tăng
    S = int(start.max()) + 1
    keys, k = torch.unique(user * S + start, return_inverse=True)

    # cộng dồn theo thứ tự (người học, mốc bắt đầu), float64 vì bên dưới trừ hai số lớn
    total = torch.cumsum(group_sum(values.double(), k), dim=0)

    # first = vị trí cặp đầu tiên của cùng người học (key nhỏ nhất ≥ user·S)
    first = torch.searchsorted(keys, keys // S * S)

    # phần cộng dồn của các người học đứng trước, 0 nếu không có
    before = torch.where((first > 0).unsqueeze(1), total[(first - 1).clamp(min=0)], 0.0)

    # chỉ còn các khóa của v có start ≤ start của cặp này
    return (total - before)[k]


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


def attention_score(input_dim, hidden_dim):
    # s = aᵀ · tanh(W·x + b), a = 0 lúc đầu nên softmax đều, attention = mean
    score = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1, bias=False))
    nn.init.zeros_(score[2].weight)
    return score


class HGSDPNoEnrollment(nn.Module):
    # Ablation: bỏ h khỏi z, giữ p như cũ (p vẫn chứa h ở các khóa khác), z = [q_e ‖ p]
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        # W0, b0: D -> d
        self.encoder = nn.Linear(input_dim, hidden_dim)

        # p_empty: học được, dùng khi người học chỉ có 1 khóa, [2d]
        self.p_empty = nn.Parameter(torch.zeros(2 * hidden_dim))

        # W1, b1: 3d -> d, rồi W2, b2: d -> 1
        self.head = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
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

        # p = (s_v − r) / (n_v − 1), [N, 2d]
        p = (s - r) / (n - 1).clamp(min=1)

        # n_v = 1  ->  p = p_empty
        p = torch.where(n > 1, p, self.p_empty)

        # z = [q_e ‖ p], [N, 3d]
        z = torch.cat([q, p], dim=1)

        # logit = W2 · Dropout(ReLU(W1·z + b1)) + b2, [N]
        return self.head(z).squeeze(-1)


class HGSDPAttCourse(nn.Module):
    # Mean vs Attention: q_e là attention pooling trong khóa thay cho trung bình, phần còn lại như HG-SDP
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

        # s_u = aᵀ · tanh(W_a·h_u + b_a), tạo sau cùng để các phần trên khởi tạo giống HG-SDP
        self.course_score = attention_score(hidden_dim, hidden_dim)

    def forward(self, x, course, user):
        # h = x·W0 + b0, [N, d]
        h = self.encoder(x)

        # q_e = Σ_{u∈e} α_u · h_u,  α_u = softmax_{u∈e}(s_u), [N, d]
        q = attention_pool(h, self.course_score(h), course)

        # r = [h ‖ q_e], [N, 2d]
        r = torch.cat([h, q], dim=1)

        # s_v = Σ_{e'∋v} r_{v,e'}, [N, 2d]
        s = group_sum(r, user)[user]

        # n_v = số khóa học của người học v, [N, 1]
        n = torch.bincount(user)[user].unsqueeze(1)

        # p = (s_v − r) / (n_v − 1), [N, 2d]
        p = (s - r) / (n - 1).clamp(min=1)

        # n_v = 1  ->  p = p_empty
        p = torch.where(n > 1, p, self.p_empty)

        # z = [h ‖ q_e ‖ p], [N, 4d]
        z = torch.cat([h, q, p], dim=1)

        # logit = W2 · Dropout(ReLU(W1·z + b1)) + b2, [N]
        return self.head(z).squeeze(-1)


class HGSDPAttLearner(nn.Module):
    # Mean vs Attention: p là attention pooling trên các khóa khác của người học, phần còn lại như HG-SDP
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

        # t_{v,e'} = bᵀ · tanh(W_b·r_{v,e'} + c_b), tạo sau cùng để các phần trên khởi tạo giống HG-SDP
        self.learner_score = attention_score(2 * hidden_dim, hidden_dim)

    def forward(self, x, course, user):
        # h = x·W0 + b0, [N, d]
        h = self.encoder(x)

        # q_e = (1/|e|) · Σ_{u∈e} h_u, [N, d]
        q = group_mean(h, course)[course]

        # r = [h ‖ q_e], [N, 2d]
        r = torch.cat([h, q], dim=1)

        # p = Σ_{e'∋v, e'≠e} β_{e'} · r_{v,e'},  β_{e'} = softmax_{e'∋v, e'≠e}(t_{v,e'}), [N, 2d]
        p = attention_pool_others(r, self.learner_score(r), user)

        # n_v = số khóa học của người học v, [N, 1]
        n = torch.bincount(user)[user].unsqueeze(1)

        # n_v = 1  ->  p = p_empty
        p = torch.where(n > 1, p, self.p_empty)

        # z = [h ‖ q_e ‖ p], [N, 4d]
        z = torch.cat([h, q, p], dim=1)

        # logit = W2 · Dropout(ReLU(W1·z + b1)) + b2, [N]
        return self.head(z).squeeze(-1)


class HGSDPAtt(nn.Module):
    # Mean vs Attention: attention pooling ở cả q_e (trong khóa) và p (các khóa khác của người học)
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

        # s_u và t_{v,e'}, tạo sau cùng để các phần trên khởi tạo giống HG-SDP
        self.course_score = attention_score(hidden_dim, hidden_dim)
        self.learner_score = attention_score(2 * hidden_dim, hidden_dim)

    def forward(self, x, course, user):
        # h = x·W0 + b0, [N, d]
        h = self.encoder(x)

        # q_e = Σ_{u∈e} α_u · h_u,  α_u = softmax_{u∈e}(s_u), [N, d]
        q = attention_pool(h, self.course_score(h), course)

        # r = [h ‖ q_e], [N, 2d]
        r = torch.cat([h, q], dim=1)

        # p = Σ_{e'∋v, e'≠e} β_{e'} · r_{v,e'},  β_{e'} = softmax_{e'∋v, e'≠e}(t_{v,e'}), [N, 2d]
        p = attention_pool_others(r, self.learner_score(r), user)

        # n_v = số khóa học của người học v, [N, 1]
        n = torch.bincount(user)[user].unsqueeze(1)

        # n_v = 1  ->  p = p_empty
        p = torch.where(n > 1, p, self.p_empty)

        # z = [h ‖ q_e ‖ p], [N, 4d]
        z = torch.cat([h, q, p], dim=1)

        # logit = W2 · Dropout(ReLU(W1·z + b1)) + b2, [N]
        return self.head(z).squeeze(-1)


class HGSDPIncludeTarget(nn.Module):
    # Include target (I1): p là trung bình trên mọi khóa của người học, kể cả khóa đang xét; không có p_empty
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        # W0, b0: D -> d
        self.encoder = nn.Linear(input_dim, hidden_dim)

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

        # p = (1/n_v) · Σ_{e'∋v} r_{v,e'}, kể cả e' = e; n_v = 1 thì p = r, [N, 2d]
        p = group_mean(r, user)[user]

        # z = [h ‖ q_e ‖ p], [N, 4d]
        z = torch.cat([h, q, p], dim=1)

        # logit = W2 · Dropout(ReLU(W1·z + b1)) + b2, [N]
        return self.head(z).squeeze(-1)


class HGSDPIncludeTargetEmpty(nn.Module):
    # Include target (I2): như I1 nhưng giữ p_empty khi người học chỉ có 1 khóa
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

        # p = (1/n_v) · Σ_{e'∋v} r_{v,e'}, kể cả e' = e, [N, 2d]
        p = group_mean(r, user)[user]

        # n_v = số khóa học của người học v, [N, 1]
        n = torch.bincount(user)[user].unsqueeze(1)

        # n_v = 1  ->  p = p_empty
        p = torch.where(n > 1, p, self.p_empty)

        # z = [h ‖ q_e ‖ p], [N, 4d]
        z = torch.cat([h, q, p], dim=1)

        # logit = W2 · Dropout(ReLU(W1·z + b1)) + b2, [N]
        return self.head(z).squeeze(-1)


class HGSDPZeroEmpty(nn.Module):
    # Exclude target, p = 0 khi người học chỉ có 1 khóa (I4): như HG-SDP nhưng không có p_empty học được
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        # W0, b0: D -> d
        self.encoder = nn.Linear(input_dim, hidden_dim)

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

        # n_v = 1  ->  p = 0 (trung bình trên tập rỗng)
        p = torch.where(n > 1, p, 0.0)

        # z = [h ‖ q_e ‖ p], [N, 4d]
        z = torch.cat([h, q, p], dim=1)

        # logit = W2 · Dropout(ReLU(W1·z + b1)) + b2, [N]
        return self.head(z).squeeze(-1)


class HGSDPIncludeCount(nn.Module):
    # Include target + số khóa (I3): p = mean mọi khóa của người học, kể cả khóa đang xét (như user mean của CFIN);
    # không có p_empty, thay bằng log n_v (như user_enroll_num của CFIN), z = [h ‖ q_e ‖ p ‖ log n_v]
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        # W0, b0: D -> d
        self.encoder = nn.Linear(input_dim, hidden_dim)

        # W1, b1: 4d + 1 -> d, rồi W2, b2: d -> 1
        self.head = nn.Sequential(
            nn.Linear(4 * hidden_dim + 1, hidden_dim),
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

        # p = (1/n_v) · Σ_{e'∋v} r_{v,e'}, kể cả e' = e; n_v = 1 thì p = r, [N, 2d]
        p = group_mean(r, user)[user]

        # c = log n_v, n_v = số khóa học của người học v; n_v = 1 thì c = 0, [N, 1]
        c = torch.log(torch.bincount(user)[user].unsqueeze(1).float())

        # z = [h ‖ q_e ‖ p ‖ c], [N, 4d + 1]
        z = torch.cat([h, q, p, c], dim=1)

        # logit = W2 · Dropout(ReLU(W1·z + b1)) + b2, [N]
        return self.head(z).squeeze(-1)


class HGSDPContextH(nn.Module):
    # p chỉ có h: p = trung bình h_{v,e'} ở các khóa khác, không có q_e'; z vẫn giữ q_e của khóa đang xét
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        # W0, b0: D -> d
        self.encoder = nn.Linear(input_dim, hidden_dim)

        # p_empty: học được, dùng khi người học chỉ có 1 khóa, [d]
        self.p_empty = nn.Parameter(torch.zeros(hidden_dim))

        # W1, b1: 3d -> d, rồi W2, b2: d -> 1
        self.head = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, course, user):
        # h = x·W0 + b0, [N, d]
        h = self.encoder(x)

        # q_e = (1/|e|) · Σ_{u∈e} h_u, [N, d]
        q = group_mean(h, course)[course]

        # s_v = Σ_{e'∋v} h_{v,e'}, [N, d]
        s = group_sum(h, user)[user]

        # n_v = số khóa học của người học v, [N, 1]
        n = torch.bincount(user)[user].unsqueeze(1)

        # p = (s_v − h) / (n_v − 1), trung bình h ở các khóa khác của v, [N, d]
        p = (s - h) / (n - 1).clamp(min=1)

        # n_v = 1  ->  p = p_empty
        p = torch.where(n > 1, p, self.p_empty)

        # z = [h ‖ q_e ‖ p], [N, 3d]
        z = torch.cat([h, q, p], dim=1)

        # logit = W2 · Dropout(ReLU(W1·z + b1)) + b2, [N]
        return self.head(z).squeeze(-1)


class HGSDPContextQ(nn.Module):
    # p chỉ có q: p = trung bình q_e' ở các khóa khác, không có h_{v,e'}; z vẫn giữ h và q_e của khóa đang xét
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        # W0, b0: D -> d
        self.encoder = nn.Linear(input_dim, hidden_dim)

        # p_empty: học được, dùng khi người học chỉ có 1 khóa, [d]
        self.p_empty = nn.Parameter(torch.zeros(hidden_dim))

        # W1, b1: 3d -> d, rồi W2, b2: d -> 1
        self.head = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, course, user):
        # h = x·W0 + b0, [N, d]
        h = self.encoder(x)

        # q_e = (1/|e|) · Σ_{u∈e} h_u, [N, d]
        q = group_mean(h, course)[course]

        # s_v = Σ_{e'∋v} q_e', [N, d]
        s = group_sum(q, user)[user]

        # n_v = số khóa học của người học v, [N, 1]
        n = torch.bincount(user)[user].unsqueeze(1)

        # p = (s_v − q_e) / (n_v − 1), trung bình q_e' của các khóa khác của v, [N, d]
        p = (s - q) / (n - 1).clamp(min=1)

        # n_v = 1  ->  p = p_empty
        p = torch.where(n > 1, p, self.p_empty)

        # z = [h ‖ q_e ‖ p], [N, 3d]
        z = torch.cat([h, q, p], dim=1)

        # logit = W2 · Dropout(ReLU(W1·z + b1)) + b2, [N]
        return self.head(z).squeeze(-1)


class HGSDPFlag(nn.Module):
    # Thay p bằng cờ f = 1 nếu người học có khóa khác, 0 nếu không, z = [h ‖ q_e ‖ f]
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        # W0, b0: D -> d
        self.encoder = nn.Linear(input_dim, hidden_dim)

        # W1, b1: 2d + 1 -> d, rồi W2, b2: d -> 1
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, course, user):
        # h = x·W0 + b0, [N, d]
        h = self.encoder(x)

        # q_e = (1/|e|) · Σ_{u∈e} h_u, [N, d]
        q = group_mean(h, course)[course]

        # n_v = số khóa học của người học v, [N, 1]
        n = torch.bincount(user)[user].unsqueeze(1)

        # f = 1 nếu n_v > 1, [N, 1]
        f = (n > 1).float()

        # z = [h ‖ q_e ‖ f], [N, 2d + 1]
        z = torch.cat([h, q, f], dim=1)

        # logit = W2 · Dropout(ReLU(W1·z + b1)) + b2, [N]
        return self.head(z).squeeze(-1)


class HGSDPCausal(nn.Module):
    # Causal: p chỉ lấy các khóa khác bắt đầu trước hoặc cùng lúc với khóa đang xét
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        # W0, b0: D -> d
        self.encoder = nn.Linear(input_dim, hidden_dim)

        # p_empty: học được, dùng khi không còn khóa nào sau khi lọc, [2d]
        self.p_empty = nn.Parameter(torch.zeros(2 * hidden_dim))

        # W1, b1: 4d -> d, rồi W2, b2: d -> 1
        self.head = nn.Sequential(
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        # thứ tự bắt đầu của từng khóa, không học, [số khóa]
        self.register_buffer("start", course_start())

    def learner_context(self, r, course, user):
        # start(e) của từng lượt đăng ký, [N]
        start = self.start[course]

        # Σ_{e'∋v, start(e') ≤ start(e)} r_{v,e'}, kể cả e, [N, 2d]
        s = sum_started_before(r, user, start)

        # m = số khóa e' ≠ e của v còn lại sau khi lọc start(e') ≤ start(e), [N, 1]
        m = sum_started_before(torch.ones_like(r[:, :1]), user, start) - 1

        # p = (s − r) / m, trung bình trên m khóa còn lại, [N, 2d]
        p = ((s - r.double()) / m.clamp(min=1)).float()

        # m = 0 (không còn khóa nào)  ->  p = p_empty
        return torch.where(m > 0, p, self.p_empty)

    def forward(self, x, course, user):
        # h = x·W0 + b0, [N, d]
        h = self.encoder(x)

        # q_e = (1/|e|) · Σ_{u∈e} h_u, [N, d]
        q = group_mean(h, course)[course]

        # r = [h ‖ q_e], [N, 2d]
        r = torch.cat([h, q], dim=1)

        # p = trung bình r trên các khóa khác của v bắt đầu trước hoặc cùng lúc với e, [N, 2d]
        p = self.learner_context(r, course, user)

        # z = [h ‖ q_e ‖ p], [N, 4d]
        z = torch.cat([h, q, p], dim=1)

        # logit = W2 · Dropout(ReLU(W1·z + b1)) + b2, [N]
        return self.head(z).squeeze(-1)
