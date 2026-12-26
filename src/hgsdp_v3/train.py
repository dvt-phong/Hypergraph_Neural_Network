import copy

import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from data import OUTPUT, SEEDS, load_data, save_prediction
from model import (HGSDP, HGSDPAtt, HGSDPAttCourse, HGSDPAttLearner, HGSDPCausal, HGSDPContextH, HGSDPContextQ,
                   HGSDPFlag, HGSDPIncludeCount, HGSDPIncludeTarget, HGSDPIncludeTargetEmpty, HGSDPNoCourse,
                   HGSDPNoEnrollment, HGSDPNoLearner, HGSDPZeroEmpty)

HIDDEN_DIM = 128
DROPOUT = 0.3
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
EPOCHS = 1000
PATIENCE = 200
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# tên thư mục kết quả -> lớp mô hình
MODELS = {
    "HG-SDP": HGSDP,                        # z = [h ‖ q_e ‖ p]
    "HG-SDP_noLearner": HGSDPNoLearner,     # z = [h ‖ q_e]
    "HG-SDP_noCourse": HGSDPNoCourse,       # z = [h ‖ mean h ở các khóa khác]
    "HG-SDP_noEnrollment": HGSDPNoEnrollment,       # z = [q_e ‖ p]
    "HG-SDP_attCourse": HGSDPAttCourse,             # q_e = attention trong khóa
    "HG-SDP_attLearner": HGSDPAttLearner,           # p = attention trên các khóa khác
    "HG-SDP_att": HGSDPAtt,                         # attention ở cả q_e và p
    "HG-SDP_include": HGSDPIncludeTarget,           # p = mean mọi khóa, kể cả e, không p_empty
    "HG-SDP_includeEmpty": HGSDPIncludeTargetEmpty, # p = mean mọi khóa, kể cả e, có p_empty
    "HG-SDP_includeCount": HGSDPIncludeCount,       # p = mean mọi khóa, kể cả e, thêm log n_v, không p_empty
    "HG-SDP_zeroEmpty": HGSDPZeroEmpty,             # p = mean các khóa khác, = 0 khi chỉ có 1 khóa
    "HG-SDP_contextH": HGSDPContextH,               # p = mean h ở các khóa khác, không có q_e'
    "HG-SDP_contextQ": HGSDPContextQ,               # p = mean q_e' ở các khóa khác, không có h
    "HG-SDP_flag": HGSDPFlag,                       # z = [h ‖ q_e ‖ cờ có khóa khác]
    "HG-SDP_causal": HGSDPCausal,                   # p chỉ từ các khóa bắt đầu trước hoặc cùng lúc
}


def predict(model, x, course, user):
    model.eval()
    with torch.no_grad():
        # prob = σ(logit)
        return torch.sigmoid(model(x, course, user)).cpu().numpy()


def train_one_seed(name, model_class, seed):
    x, y, course, user, train, val, test = load_data(seed)
    x, course, user = x.to(DEVICE), course.to(DEVICE), user.to(DEVICE)
    y_train = y[train].to(DEVICE)

    torch.manual_seed(seed)
    model = model_class(x.shape[1], HIDDEN_DIM, DROPOUT).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_auc, best_epoch, best_weights = 0, 0, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()

        # logit của mọi lượt đăng ký
        logit = model(x, course, user)

        # L = −(1/|train|) · Σ_{i∈train} [y·log σ(logit) + (1 − y)·log(1 − σ(logit))]
        loss = F.binary_cross_entropy_with_logits(logit[train], y_train)

        # g = ∂L/∂W
        loss.backward()

        # ‖g‖ ≤ 5
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)

        # W = W − Adam(g)
        optimizer.step()

        # giữ trọng số có AUC validation cao nhất
        val_auc = roc_auc_score(y[val], predict(model, x, course, user)[val])
        if val_auc > best_auc:
            best_auc, best_epoch, best_weights = val_auc, epoch, copy.deepcopy(model.state_dict())

        if epoch % 50 == 0:
            print(f"{name} seed {seed} epoch {epoch}: loss={loss.item():.4f} val_auc={val_auc:.4f} "
                  f"(tốt nhất {best_auc:.4f} ở epoch {best_epoch})", flush=True)

        # dừng sớm nếu PATIENCE epoch liền không tốt hơn
        if epoch - best_epoch >= PATIENCE:
            break

    # chấm test một lần, với trọng số tốt nhất
    model.load_state_dict(best_weights)
    prob = predict(model, x, course, user)[test]
    save_prediction(name, seed, test.numpy(), y[test].numpy(), prob)

    # lưu trọng số tốt nhất và epoch của nó, để phân tích sau và kiểm tra có chạm EPOCHS không
    torch.save({"weights": best_weights, "best_epoch": best_epoch, "val_auc": best_auc},
               OUTPUT / name / f"seed{seed}.pt")
    print(f"{name} seed {seed}: best epoch {best_epoch}, dừng ở epoch {epoch}", flush=True)


if __name__ == "__main__":
    for name, model_class in MODELS.items():
        for seed in SEEDS:
            # đã có kết quả thì bỏ qua, không chạy lại
            if (OUTPUT / name / f"seed{seed}.npz").exists():
                print(f"{name} seed {seed}: đã có, bỏ qua", flush=True)
                continue
            train_one_seed(name, model_class, seed)
