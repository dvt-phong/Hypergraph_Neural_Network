import torch

from data import load_data
from model import HGSDP, HGSDPCausal, HGSDPContextH, HGSDPContextQ, attention_pool, attention_pool_others, group_mean
from train import DEVICE, DROPOUT, HIDDEN_DIM, MODELS

torch.manual_seed(0)

# 1) attention_pool và attention_pool_others so với cách tính trực tiếp, có cả nhóm 1 phần tử
group = torch.tensor([0, 0, 0, 1, 2, 2, 3, 3, 3, 3])
values = torch.randn(10, 4)
score = torch.randn(10, 1) * 3
pool = attention_pool(values, score, group)
others = attention_pool_others(values, score, group)
for i in range(10):
    same = group == group[i]
    alpha = torch.softmax(score[same, 0], dim=0)
    assert torch.allclose(pool[i], alpha @ values[same], atol=1e-5), f"attention_pool sai ở dòng {i}"

    rest = same.clone()
    rest[i] = False
    if rest.any():
        beta = torch.softmax(score[rest, 0], dim=0)
        assert torch.allclose(others[i], beta @ values[rest], atol=1e-5), f"attention_pool_others sai ở dòng {i}"
    else:
        assert torch.all(others[i] == 0), f"nhóm 1 phần tử phải cho 0 ở dòng {i}"
print("1) attention_pool, attention_pool_others: đúng")

# 2) dữ liệu thật: mô hình attention lúc khởi tạo (a = 0) cho logit giống HG-SDP; mọi mô hình chạy được, gradient không NaN
x, y, course, user, train, val, test = load_data(1)
x, course, user, y_train = x.to(DEVICE), course.to(DEVICE), user.to(DEVICE), y[train].to(DEVICE)
torch.manual_seed(1)
full = HGSDP(x.shape[1], HIDDEN_DIM, DROPOUT).to(DEVICE).eval()
with torch.no_grad():
    logit_full = full(x, course, user)

for name, model_class in MODELS.items():
    torch.manual_seed(1)
    model = model_class(x.shape[1], HIDDEN_DIM, DROPOUT).to(DEVICE)

    # attention lúc a = 0 và zeroEmpty (p_empty của HG-SDP khởi tạo bằng 0) phải cho đúng logit của HG-SDP
    if name.startswith("HG-SDP_att") or name == "HG-SDP_zeroEmpty":
        model.eval()
        with torch.no_grad():
            gap = (model(x, course, user) - logit_full).abs().max().item()
        assert gap < 1e-4, f"{name}: lúc khởi tạo khác HG-SDP {gap:.2e}"

    model.train()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x, course, user)[train], y_train)
    loss.backward()
    bad = [p for p, w in model.named_parameters() if w.grad is not None and not torch.isfinite(w.grad).all()]
    assert not bad, f"{name}: gradient NaN/inf ở {bad}"
    print(f"2) {name}: loss={loss.item():.4f}, gradient hữu hạn")

# 3) causal: p so với tính trực tiếp = trung bình r trên các khóa khác của v có start ≤ start(e),
#    chia cho số khóa còn lại sau khi lọc; không còn khóa nào thì p_empty
torch.manual_seed(1)
causal = HGSDPCausal(x.shape[1], HIDDEN_DIM, DROPOUT).to(DEVICE).eval()
with torch.no_grad():
    # p_empty = 7 để không lẫn với p = 0
    causal.p_empty.fill_(7.0)
    h = causal.encoder(x)
    r = torch.cat([h, group_mean(h, course)[course]], dim=1)
    p = causal.learner_context(r, course, user)

start = causal.start[course]
n = torch.bincount(user)[user]
index = torch.arange(len(user), device=DEVICE)
cases = {"không bị lọc": 0, "bị lọc bớt": 0, "lọc hết -> p_empty": 0, "1 khóa -> p_empty": 0}
torch.manual_seed(0)
for i in torch.randperm(len(user))[:500].tolist():
    # các khóa khác của cùng người học, rồi chỉ giữ start ≤ start(e)
    others = (user == user[i]) & (index != i)
    kept = others & (start <= start[i])
    if kept.any():
        expected = r[kept].mean(0)
        cases["không bị lọc" if kept.sum() == others.sum() else "bị lọc bớt"] += 1
    else:
        expected = causal.p_empty
        cases["1 khóa -> p_empty" if n[i] == 1 else "lọc hết -> p_empty"] += 1
    assert torch.allclose(p[i], expected, atol=1e-4), f"causal: p của lượt đăng ký {i} sai"
print("3) causal đúng trên 500 lượt đăng ký:", cases)

# 4) mọi khóa cùng mốc bắt đầu thì causal = HG-SDP
torch.manual_seed(1)
causal = HGSDPCausal(x.shape[1], HIDDEN_DIM, DROPOUT).to(DEVICE).eval()
causal.start.zero_()
with torch.no_grad():
    gap = (causal(x, course, user) - logit_full).abs().max().item()
assert gap < 1e-4, f"causal với start = 0 khác HG-SDP {gap:.2e}"
print(f"4) causal với mọi start bằng nhau = HG-SDP (lệch {gap:.1e})")

# 5) p chỉ có h / chỉ có q: HG-SDP với các cột W1 của nửa còn lại trong p bằng 0 phải cho đúng logit đó
#    W1 của HG-SDP nhân với [h ‖ q_e ‖ mean h ‖ mean q_e'], mỗi phần d cột
d = HIDDEN_DIM
for name, model_class, kept, dropped in [("contextH", HGSDPContextH, slice(2 * d, 3 * d), slice(3 * d, 4 * d)),
                                         ("contextQ", HGSDPContextQ, slice(3 * d, 4 * d), slice(2 * d, 3 * d))]:
    torch.manual_seed(1)
    full = HGSDP(x.shape[1], HIDDEN_DIM, DROPOUT).to(DEVICE).eval()
    part = model_class(x.shape[1], HIDDEN_DIM, DROPOUT).to(DEVICE).eval()
    with torch.no_grad():
        # p_empty khác 0 để kiểm tra cả người học chỉ có 1 khóa
        full.p_empty.normal_()
        full.head[0].weight[:, dropped] = 0

        # chép trọng số của HG-SDP sang, bỏ các cột bằng 0
        part.encoder.load_state_dict(full.encoder.state_dict())
        part.p_empty.copy_(full.p_empty[kept.start - 2 * d:kept.stop - 2 * d])
        part.head[0].weight.copy_(torch.cat([full.head[0].weight[:, :2 * d], full.head[0].weight[:, kept]], dim=1))
        part.head[0].bias.copy_(full.head[0].bias)
        part.head[3].load_state_dict(full.head[3].state_dict())
        gap = (part(x, course, user) - full(x, course, user)).abs().max().item()
    assert gap < 1e-3, f"{name} khác HG-SDP bỏ nửa p {gap:.2e}"
    print(f"5) {name} = HG-SDP bỏ nửa còn lại của p (lệch {gap:.1e})")
print("KIỂM TRA XONG")
