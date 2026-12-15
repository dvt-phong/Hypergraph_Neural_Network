import copy

import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

import sys
from pathlib import Path

# dùng chung data.py của mô hình: cùng dữ liệu, cùng cách chia, cùng cách chấm
sys.path.append(str(Path(__file__).resolve().parents[1] / "hgsdp_v3"))
from data import SEEDS, load_data, save_prediction

MODELS = ["LSTM", "GRU", "CNN", "CNN-RNN"]
DAYS = 35
HIDDEN_DIM = 64
DROPOUT = 0.3
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
BATCH_SIZE = 512
EPOCHS = 200
PATIENCE = 20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class SequenceModel(nn.Module):
    def __init__(self, name, input_dim):
        super().__init__()
        self.name = name
        if name == "LSTM":
            self.rnn = nn.LSTM(1, HIDDEN_DIM, batch_first=True)
        if name == "GRU":
            self.rnn = nn.GRU(1, HIDDEN_DIM, batch_first=True)
        if name == "CNN":
            self.conv = nn.Sequential(nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(),
                                      nn.Conv1d(32, HIDDEN_DIM, 3, padding=1), nn.ReLU())
        if name == "CNN-RNN":
            self.conv = nn.Sequential(nn.Conv1d(1, 32, 3, padding=1), nn.ReLU())
            self.rnn = nn.LSTM(32, HIDDEN_DIM, batch_first=True)
        self.head = nn.Sequential(nn.Linear(HIDDEN_DIM + input_dim - DAYS, HIDDEN_DIM), nn.ReLU(),
                                  nn.Dropout(DROPOUT), nn.Linear(HIDDEN_DIM, 1))

    def forward(self, x):
        # days = 35 cột đầu, đọc như chuỗi thời gian, [B, 1, 35]
        days = x[:, :DAYS].unsqueeze(1)

        # rest = các cột còn lại, [B, D − 35]
        rest = x[:, DAYS:]

        # c = ReLU(Conv(days)), [B, kênh, 35]
        if self.name in ["CNN", "CNN-RNN"]:
            days = self.conv(days)

        if self.name == "CNN":
            # s = max theo thời gian của c, [B, 64]
            s = days.amax(dim=2)
        else:
            # s = trạng thái ẩn ở ngày cuối cùng, [B, 64]
            s = self.rnn(days.transpose(1, 2))[0][:, -1]

        # logit = W2 · Dropout(ReLU(W1·[s ‖ rest] + b1)) + b2, [B]
        return self.head(torch.cat([s, rest], dim=1)).squeeze(-1)


def predict(model, x):
    model.eval()
    with torch.no_grad():
        # prob = σ(logit)
        return torch.cat([torch.sigmoid(model(part.to(DEVICE))).cpu() for part in x.split(4096)]).numpy()


def train_one_seed(name, seed):
    x, y, _, _, train, val, test = load_data(seed)
    x_train, y_train = x[train], y[train]

    torch.manual_seed(seed)
    model = SequenceModel(name, x.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    generator = torch.Generator().manual_seed(seed)

    best_auc, best_epoch, best_weights = 0, 0, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch in torch.randperm(len(y_train), generator=generator).split(BATCH_SIZE):
            optimizer.zero_grad()

            # L = −(1/|batch|) · Σ [y·log σ(logit) + (1 − y)·log(1 − σ(logit))]
            loss = F.binary_cross_entropy_with_logits(model(x_train[batch].to(DEVICE)), y_train[batch].to(DEVICE))

            # g = ∂L/∂W
            loss.backward()

            # ‖g‖ ≤ 5
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)

            # W = W − Adam(g)
            optimizer.step()

        # giữ trọng số có AUC validation cao nhất
        val_auc = roc_auc_score(y[val], predict(model, x[val]))
        if val_auc > best_auc:
            best_auc, best_epoch, best_weights = val_auc, epoch, copy.deepcopy(model.state_dict())

        # dừng sớm nếu PATIENCE epoch liền không tốt hơn
        if epoch - best_epoch >= PATIENCE:
            break

    # chấm test một lần, với trọng số tốt nhất
    model.load_state_dict(best_weights)
    save_prediction(name, seed, test.numpy(), y[test].numpy(), predict(model, x[test]))


if __name__ == "__main__":
    for name in MODELS:
        for seed in SEEDS:
            train_one_seed(name, seed)
