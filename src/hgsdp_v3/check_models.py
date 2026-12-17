import torch

from data import load_data
from model import HGSDP, attention_pool, attention_pool_others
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

    if name.startswith("HG-SDP_att"):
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
print("KIỂM TRA XONG")
