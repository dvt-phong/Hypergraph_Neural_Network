# HG-SDP with one hyperedge group: HGNN branch, MLP branch, linear classifier; and HG-SDP-ACM.
# - HGNN https://github.com/iMoonLab/HGNN
# - ACM-GNN https://github.com/SitaoLuan/ACM-GNN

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
#   Z_self identity  (MLP on X),
#   Z_lp   MLP on G·X (diagnostic only: config mlp_gx).
class HGSDP(nn.Module):
    def __init__(self, input_dim, settings):
        super().__init__()
        use_hp = settings.get("use_hp", False)
        use_lp = settings.get("use_lp", False)
        if not (settings["use_hgnn"] or settings["use_mlp"] or use_hp or use_lp):
            raise ValueError("the model needs at least one branch")
        hidden_dim = settings["hidden_dim"]
        classifier_dim = 0
        self.hgnn = None
        self.mlp = None
        self.hp = None
        self.lp = None
        if settings["use_hgnn"]:
            self.hgnn = HGNNBranch(input_dim, hidden_dim, settings["dropout"], settings["hgnn_layers"])
            classifier_dim += hidden_dim
        if use_hp:
            self.hp = MLPBranch(input_dim, hidden_dim, settings["dropout"], settings["mlp_layers"])
            classifier_dim += hidden_dim
        if use_lp:
            self.lp = MLPBranch(input_dim, hidden_dim, settings["dropout"], settings["mlp_layers"])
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
        if self.lp is not None:
            parts.append(self.lp(graph.propagate(x)))                    # Z_lp = MLP(G·X)
        if self.mlp is not None:
            parts.append(self.mlp(x))                                    # Z_self
        return self.classifier(torch.cat(parts, dim=1)).squeeze(-1)


# One adaptive filterbank layer (ACM, Luan et al., NeurIPS 2022) on the hypergraph filters of
# Feng et al. (2019): low-pass G, high-pass Δ = I − G, identity I (G + Δ = I).
#   step 1: H_c = ReLU(F_c·Z·W_c) for every channel c, with F_L = G, F_H = Δ, F_I = I;
#   step 2: α̃_c = Sigmoid(H_c·w̃_c);  [α_c] = Softmax(([α̃_c] / T)·W_Mix), one row per node, sum 1;
#   step 3: Z' = ReLU(Σ_c diag(α_c)·H_c).
# W_c and w̃_c have no bias (as the formulas); W_Mix starts at the identity (our choice).
# fixed_alpha: α_c = 1/k for the k channels, no w̃ and no W_Mix.
class ACMLayer(nn.Module):
    def __init__(self, input_dim, output_dim, channels, temperature, fixed_alpha):
        super().__init__()
        self.channels = channels
        self.temperature = temperature
        self.fixed_alpha = fixed_alpha
        self.weights = nn.ModuleDict({c: nn.Linear(input_dim, output_dim, bias=False) for c in channels})
        if not fixed_alpha:
            self.attention = nn.ModuleDict({c: nn.Linear(output_dim, 1, bias=False) for c in channels})
            self.mix = nn.Parameter(torch.eye(len(channels)))           # W_Mix, k × k
        self.alpha = None              # α of the last forward, [N, k]
        self.channel_outputs = None    # H_c of the last forward, for the auxiliary losses

    @staticmethod
    def filtered(channel, z, graph):
        if channel == "L":
            return graph.propagate(z)                                    # G·Z
        if channel == "H":
            return graph.highpass(z)                                     # Δ·Z = Z − G·Z
        return z                                                         # I·Z

    def forward(self, z, graph):
        # F_c·Z·W_c = F_c·(Z·W_c): the filters are linear and W_c has no bias.
        outputs = [torch.relu(self.filtered(c, self.weights[c](z), graph)) for c in self.channels]
        if self.fixed_alpha:
            alpha = torch.full((z.shape[0], len(self.channels)), 1.0 / len(self.channels), device=z.device)
        else:
            raw = torch.sigmoid(torch.cat([self.attention[c](h) for c, h in zip(self.channels, outputs)], dim=1))
            alpha = torch.softmax((raw / self.temperature) @ self.mix, dim=1)
        self.alpha = alpha.detach()
        self.channel_outputs = outputs
        mixed = sum(alpha[:, i:i + 1] * h for i, h in enumerate(outputs))
        return torch.relu(mixed)


# HG-SDP-ACM (version B): ACM layers replace the HGNN and MLP branches; dropout between the layers;
# logit = Z^(L)·w_out + b. use_mlp adds an MLP(X) branch joined at the end (variant acm_b_mlp).
# aux_lambda > 0: one linear head per channel of the last layer, for the auxiliary losses.
class HGSDPACM(nn.Module):
    def __init__(self, input_dim, settings):
        super().__init__()
        hidden_dim = settings["hidden_dim"]
        dims = [input_dim] + [hidden_dim] * settings["acm_layers"]
        self.layers = nn.ModuleList(
            ACMLayer(dims[i], dims[i + 1], settings["channels"], settings["temperature"], settings["fixed_alpha"])
            for i in range(settings["acm_layers"]))
        self.dropout = nn.Dropout(settings["dropout"])
        self.mlp = None
        classifier_dim = hidden_dim
        if settings["use_mlp"]:
            self.mlp = MLPBranch(input_dim, hidden_dim, settings["dropout"], settings["mlp_layers"])
            classifier_dim += hidden_dim
        self.classifier = nn.Linear(classifier_dim, 1)
        self.aux_heads = None
        if settings["aux_lambda"] > 0:
            self.aux_heads = nn.ModuleList(nn.Linear(hidden_dim, 1) for _ in settings["channels"])
        self.aux_logits = []           # per-channel logits of the last forward (aux_lambda > 0)

    def forward(self, x, graph):
        z = x
        for number, layer in enumerate(self.layers):
            z = layer(z, graph)
            if number < len(self.layers) - 1:
                z = self.dropout(z)
        if self.aux_heads is not None:
            last = self.layers[-1].channel_outputs
            self.aux_logits = [head(h).squeeze(-1) for head, h in zip(self.aux_heads, last)]
        if self.mlp is not None:
            z = torch.cat([z, self.mlp(x)], dim=1)
        return self.classifier(z).squeeze(-1)

    # α of every layer from the last forward: [layers, N, k].
    def alphas(self):
        return torch.stack([layer.alpha for layer in self.layers])


def build_model(input_dim, settings):
    if settings.get("model", "hgsdp") == "acm_b":
        return HGSDPACM(input_dim, settings)
    return HGSDP(input_dim, settings)
