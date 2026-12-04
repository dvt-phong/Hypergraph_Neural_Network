# Data of one seed and the hypergraph of one hyperedge group (Course, Object or User).

import numpy as np
import torch

import config


# X, labels, split and course of every node of one dataset and seed.
def load(dataset, seed):
    info = config.DATASETS[dataset]
    path = info["dir"] / info["file"].format(seed=seed)
    with np.load(path) as bundle:
        split = bundle["split"]
        data = {
            "dataset": dataset,
            "path": str(path),
            "features": np.ascontiguousarray(bundle["X"], dtype=np.float32),
            "labels": bundle["label"].astype(np.float32),
            "course_id": bundle["course_id"],
            "train_index": np.flatnonzero(split == "train"),             # nodes of the loss
            "validation_index": np.flatnonzero(split == "validation"),   # nodes of early stopping
            "test_index": np.flatnonzero(split == "test"),               # nodes scored once at the end
        }
    return data


# Course: one hyperedge per course, with all its enrollments. Every node is in exactly one hyperedge.
def course_memberships(data):
    _, edge_of_node = np.unique(data["course_id"], return_inverse=True)
    return np.arange(len(edge_of_node)), edge_of_node


# Memberships of one family of the hypergraph.npz of step 4 of the existing pipeline (|e| ≥ 2 already).
def old_family_memberships(data, family):
    path = config.DATASETS[data["dataset"]]["dir"] / "hypergraph.npz"
    with np.load(path) as bundle:
        if int(bundle["num_nodes"]) != len(data["labels"]):
            raise ValueError(f"{path} and the features do not have the same nodes")
        family_edge = bundle["edge_family"] == config.OLD_EDGE_FAMILIES.index(family)
        member = family_edge[bundle["edge_ids"]]
        return bundle["node_ids"][member], bundle["edge_ids"][member]


# Object: one hyperedge per learning object (video, problem, forum thread, ... of a course; OULAD: one
# site of a module presentation), with the enrollments that used it in course days 0–34. A node may be
# in many Object hyperedges, or in none (no object used): then it has no neighbour.
def object_memberships(data):
    return old_family_memberships(data, "object")


# User: one hyperedge per learner, with all their enrollments (every course, whatever its start date).
# A learner with one enrollment has no hyperedge (|e| ≥ 2): that node has no neighbour.
def user_memberships(data):
    return old_family_memberships(data, "user")


MEMBERSHIPS = {"course": course_memberships, "object": object_memberships, "user": user_memberships}


# Hypergraph of one group over every node (train, validation and test: transductive, features only).
# Hyperedges with fewer than 2 nodes are dropped. W = I, no self-loop.
class Hypergraph:
    def __init__(self, group, data):
        node_ids, edge_ids = MEMBERSHIPS[group](data)
        edges, edge_ids = np.unique(edge_ids, return_inverse=True)       # ids 0..E-1
        edge_size = np.bincount(edge_ids, minlength=len(edges))
        keep = (edge_size >= 2)[edge_ids]
        kept_edges, edge_ids = np.unique(edge_ids[keep], return_inverse=True)
        node_ids = node_ids[keep]

        self.group = group
        self.num_nodes = len(data["labels"])
        self.num_edges = len(kept_edges)
        self.num_memberships = len(node_ids)
        index = torch.as_tensor(np.stack([node_ids, edge_ids]), dtype=torch.int64)
        ones = torch.ones(len(node_ids))
        self.H = torch.sparse_coo_tensor(index, ones, (self.num_nodes, self.num_edges),
                                         check_invariants=True).coalesce()
        self.H_T = torch.sparse_coo_tensor(index.flip(0), ones, (self.num_edges, self.num_nodes),
                                           check_invariants=True).coalesce()
        node_degree = torch.zeros(self.num_nodes).index_add_(0, index[0], ones)      # d(v) = Σ_e h(v,e)
        edge_degree = torch.zeros(self.num_edges).index_add_(0, index[1], ones)      # δ(e) = Σ_v h(v,e)
        self.num_isolated = int((node_degree == 0).sum())                # nodes without any hyperedge
        node_scale = torch.zeros(self.num_nodes)
        node_scale[node_degree > 0] = node_degree[node_degree > 0].rsqrt()
        self.node_scale = node_scale.unsqueeze(1)                        # d(v)^-1/2 (0 if no hyperedge)
        self.edge_scale = (1.0 / edge_degree).unsqueeze(1)               # δ(e)^-1

    def to(self, device):
        for name in ("H", "H_T", "node_scale", "edge_scale"):
            setattr(self, name, getattr(self, name).to(device))
        return self

    # G·Z with G = Dv^-1/2 · H · W · De^-1 · H^T · Dv^-1/2, W = I, never built as an N×N matrix.
    def propagate(self, z):
        edge_z = torch.sparse.mm(self.H_T, z * self.node_scale) * self.edge_scale   # De^-1·H^T·Dv^-1/2·Z
        return torch.sparse.mm(self.H, edge_z) * self.node_scale                    # Dv^-1/2·H·(...)

    # Δ·Z = (I − G)·Z, the high-pass filter (hypergraph Laplacian, Feng et al. 2019); G + Δ = I.
    # Course (d(v) = 1): x_v minus the mean of its course.
    def highpass(self, z):
        return z - self.propagate(z)
