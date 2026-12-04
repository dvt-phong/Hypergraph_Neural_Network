# HG-SDP with one hyperedge group: HGNN branch, MLP branch, linear classifier.
# - HGNN https://github.com/iMoonLab/HGNN

import torch
from torch import nn


# HGNN branch, L layers: Z_l = ReLU(G·(Z_{l-1}·Θ_l + b_l)), dropout after every layer but the last.
class HGNNBranch(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout, layers):
        super().__init__()
        dims = [input_dim] + [hidden_dim] * layers
        self.layers = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(layers))
        self.dropout = nn.Dropout(dropout)                               # off in model.eval()

    def forward(self, x, graph):
        z = x
        for number, layer in enumerate(self.layers):
            z = torch.relu(graph.propagate(layer(z)))
            if number < len(self.layers) - 1:
                z = self.dropout(z)
        return z


# MLP branch, L layers: Z_l = ReLU(Z_{l-1}·A_l + c_l), dropout after every layer but the last.
class MLPBranch(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout, layers):
        super().__init__()
        dims = [input_dim] + [hidden_dim] * layers
        self.layers = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(layers))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        z = x
        for number, layer in enumerate(self.layers):
            z = torch.relu(layer(z))
            if number < len(self.layers) - 1:
                z = self.dropout(z)
        return z


# logit = [Z_hg ‖ Z_hp ‖ Z_self]·u + b, every branch optional:
#   Z_hg   low-pass  (HGNN on G),
#   Z_hp   high-pass (MLP_H on Δ·X, Δ = I − G; ACM, Luan et al. 2022, version A: joined at the end),
#   Z_self identity  (MLP on X).
class HGSDP(nn.Module):
    def __init__(self, input_dim, settings):
        super().__init__()
        use_hp = settings.get("use_hp", False)
        if not (settings["use_hgnn"] or settings["use_mlp"] or use_hp):
            raise ValueError("the model needs at least one branch")
        hidden_dim = settings["hidden_dim"]
        classifier_dim = 0
        self.hgnn = None
        self.mlp = None
        self.hp = None
        if settings["use_hgnn"]:
            self.hgnn = HGNNBranch(input_dim, hidden_dim, settings["dropout"], settings["hgnn_layers"])
            classifier_dim += hidden_dim
        if use_hp:
            self.hp = MLPBranch(input_dim, hidden_dim, settings["dropout"], settings["mlp_layers"])
            classifier_dim += hidden_dim
        if settings["use_mlp"]:
            self.mlp = MLPBranch(input_dim, hidden_dim, settings["dropout"], settings["mlp_layers"])
            classifier_dim += hidden_dim
        self.classifier = nn.Linear(classifier_dim, 1)

    # Logits of every node. Shapes: x [N, D] -> [N].
    def forward(self, x, graph):
        parts = []
        if self.hgnn is not None:
            parts.append(self.hgnn(x, graph))                            # Z_hg
        if self.hp is not None:
            parts.append(self.hp(graph.highpass(x)))                     # Z_hp = MLP_H(Δ·X)
        if self.mlp is not None:
            parts.append(self.mlp(x))                                    # Z_self
        return self.classifier(torch.cat(parts, dim=1)).squeeze(-1)
