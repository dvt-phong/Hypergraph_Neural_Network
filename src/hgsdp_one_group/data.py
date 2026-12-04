# Data of one seed and the Course hypergraph.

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
            "path": str(path),
            "features": np.ascontiguousarray(bundle["X"], dtype=np.float32),
            "labels": bundle["label"].astype(np.float32),
            "course_id": bundle["course_id"],
            "train_index": np.flatnonzero(split == "train"),             # nodes of the loss
            "validation_index": np.flatnonzero(split == "validation"),   # nodes of early stopping
            "test_index": np.flatnonzero(split == "test"),               # nodes scored once at the end
        }
    return data


# Course hypergraph: one hyperedge per course, with all its enrollments (train, validation and test:
# transductive, features only). Hyperedges with fewer than 2 nodes are dropped. W = I, no self-loop.
class CourseGraph:
    def __init__(self, course_id):
        courses, edge_of_node = np.unique(course_id, return_inverse=True)
        edge_size = np.bincount(edge_of_node, minlength=len(courses))
        keep_edge = edge_size >= 2
        new_edge_id = np.cumsum(keep_edge) - 1                           # id among the kept hyperedges
        member = keep_edge[edge_of_node]                                 # node in a kept hyperedge

        self.num_nodes = len(course_id)
        self.num_courses = len(courses)
        self.num_edges = int(keep_edge.sum())
        node_ids = np.flatnonzero(member)
        edge_ids = new_edge_id[edge_of_node[member]]

        index = torch.as_tensor(np.stack([node_ids, edge_ids]), dtype=torch.int64)
        ones = torch.ones(len(node_ids))
        self.H = torch.sparse_coo_tensor(index, ones, (self.num_nodes, self.num_edges),
                                         check_invariants=True).coalesce()
        self.H_T = torch.sparse_coo_tensor(index.flip(0), ones, (self.num_edges, self.num_nodes),
                                           check_invariants=True).coalesce()
        node_degree = torch.zeros(self.num_nodes).index_add_(0, index[0], ones)      # d(v) = Σ_e h(v,e)
        edge_degree = torch.zeros(self.num_edges).index_add_(0, index[1], ones)      # δ(e) = Σ_v h(v,e)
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
