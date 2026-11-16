# graph_modules.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferenceGraphFusion(nn.Module):
    """
    Simple GNN fusion using feature-difference adjacency only.

    Inputs:
      fd, fl, fp: (B, feat_dim)

    Graph:
      3 * feat_dim scalar nodes.
      Edge strength is high when two node values are close.

    Adjacency:
      A_ij = exp(-lambda_adj * |tanh(x_i) - tanh(x_j)|), i != j
      A_ii = 0 before adding self-loops during normalization.

    No reliability head, no q scores, no learnable gates, no MLP fusion branch.
    """

    def __init__(self, z_dim=64, feat_dim=32, node_dim=16, lambda_adj=1.0, top_k=16):
        super().__init__()
        self.z_dim = int(z_dim)
        self.feat_dim = int(feat_dim)
        self.node_dim = int(node_dim)
        self.lambda_adj = float(lambda_adj)
        self.top_k = top_k

        self.num_modalities = 3
        self.num_nodes = self.num_modalities * self.feat_dim

        mod_ids = torch.cat([
            torch.zeros(self.feat_dim, dtype=torch.long),
            torch.ones(self.feat_dim, dtype=torch.long),
            2 * torch.ones(self.feat_dim, dtype=torch.long),
        ])
        self.register_buffer("mod_ids", mod_ids)
        self.register_buffer("mod_onehot", F.one_hot(mod_ids, num_classes=3).float())

        # Convert each scalar feature node into a learnable node embedding.
        self.node_lift = nn.Sequential(
            nn.Linear(1 + 3, self.node_dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm(self.node_dim),
        )

        # Message transform used by the GNN.
        self.gcn = nn.Linear(self.node_dim, self.node_dim, bias=False)
        self.ln = nn.LayerNorm(self.node_dim)

        # Graph readout projection: pooled graph features -> final z latent.
        self.out_proj = nn.Sequential(
            nn.LayerNorm(3 * self.node_dim),
            nn.Linear(3 * self.node_dim, self.z_dim),
            nn.ReLU(inplace=True),
        )

        self.last_H = None
        self.last_A = None
        self.last_alpha = None

    def _build_adjacency(self, x):
        B, N = x.shape
        if N != self.num_nodes:
            raise ValueError(f"Expected {self.num_nodes} graph nodes, got {N}")

        # Bound feature values before pairwise comparison for stable training.
        x_adj = torch.tanh(x)

        # Difference-only relation: similar node values -> stronger edge.
        diff = torch.abs(x_adj.unsqueeze(2) - x_adj.unsqueeze(1))
        A = torch.exp(-self.lambda_adj * diff)

        # Remove self-edges here. Self-loops are added later in normalization.
        eye = torch.eye(N, device=x.device, dtype=x.dtype).unsqueeze(0)
        A = A * (1.0 - eye)

        # Keep only the strongest neighbors per node for speed and stability.
        if self.top_k is not None and self.top_k < N:
            _, idx = torch.topk(A, k=self.top_k, dim=-1)
            mask = torch.zeros_like(A)
            mask.scatter_(-1, idx, 1.0)
            A = A * mask

        return A

    def _normalize_for_message_passing(self, A):
        N = A.size(1)
        eye = torch.eye(N, device=A.device, dtype=A.dtype).unsqueeze(0)
        alpha = (A + eye).float()
        alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return alpha.to(A.dtype)

    def forward(self, fd, fl, fp):
        if fd.dim() != 2 or fl.dim() != 2 or fp.dim() != 2:
            raise ValueError("fd, fl, and fp must be 2D tensors: (B, feat_dim)")
        if fd.size(1) != self.feat_dim or fl.size(1) != self.feat_dim or fp.size(1) != self.feat_dim:
            raise ValueError(
                f"Expected feature size {self.feat_dim}, "
                f"got {fd.size(1)}, {fl.size(1)}, {fp.size(1)}"
            )

        x = torch.cat([fd, fl, fp], dim=1)  # (B, 96) if feat_dim=32
        B = x.size(0)

        A = self._build_adjacency(x)        # (B, 96, 96)
        alpha = self._normalize_for_message_passing(A)

        mod = self.mod_onehot.to(device=x.device, dtype=x.dtype).unsqueeze(0).expand(B, -1, -1)
        h = self.node_lift(torch.cat([x.unsqueeze(-1), mod], dim=-1))

        # Pure GNN fusion: no MLP branch, no reliability head, no gates.
        m = torch.matmul(alpha, self.gcn(h))
        h = self.ln(h + F.relu(m))

        fd_pool = h[:, :self.feat_dim].mean(dim=1)
        fl_pool = h[:, self.feat_dim:2 * self.feat_dim].mean(dim=1)
        fp_pool = h[:, 2 * self.feat_dim:].mean(dim=1)
        z = self.out_proj(torch.cat([fd_pool, fl_pool, fp_pool], dim=1))

        self.last_H = h
        self.last_A = A
        self.last_alpha = alpha
        return z


# Backward-compatible name, in case another file still imports ReliabilityGraphFusion.
class ReliabilityGraphFusion(nn.Module):
    def __init__(self, z_dim=64, feat_dim=32, node_dim=16, lambda_adj=0.5, top_k=16):
        super().__init__()
        self.z_dim = int(z_dim)
        self.feat_dim = int(feat_dim)
        self.node_dim = int(node_dim)
        self.lambda_adj = float(lambda_adj)
        self.top_k = top_k

        self.num_modalities = 3
        self.num_nodes = self.num_modalities * self.feat_dim

        mod_ids = torch.cat([
            torch.zeros(self.feat_dim, dtype=torch.long),
            torch.ones(self.feat_dim, dtype=torch.long),
            2 * torch.ones(self.feat_dim, dtype=torch.long),
        ])
        self.register_buffer("mod_ids", mod_ids)
        self.register_buffer("mod_onehot", F.one_hot(mod_ids, num_classes=3).float())

        # Convert each scalar feature node into a learnable node embedding.
        self.node_lift = nn.Sequential(
            nn.Linear(1 + 3, self.node_dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm(self.node_dim),
        )

        # Produces one reliability value per modality: depth, lidar, prop.
        self.rel_head = nn.Sequential(
            nn.LayerNorm(self.num_nodes),
            nn.Linear(self.num_nodes, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 3),
            nn.Sigmoid(),
        )

        # Message transform used by the GNN.
        # No learnable message gate is used: message passing is always active.
        self.gcn = nn.Linear(self.node_dim, self.node_dim, bias=False)
        self.ln = nn.LayerNorm(self.node_dim)

        # Graph readout projection: pooled graph features -> final z latent.
        self.out_proj = nn.Sequential(
            nn.LayerNorm(3 * self.node_dim),
            nn.Linear(3 * self.node_dim, self.z_dim),
            nn.ReLU(inplace=True),
        )

        self.last_H = None
        self.last_A = None
        self.last_alpha = None
        self.last_q = None

    def _build_adjacency(self, x, q):
        B, N = x.shape
        if N != self.num_nodes:
            raise ValueError(f"Expected {self.num_nodes} graph nodes, got {N}")

        x_adj = torch.tanh(x)
        q_node = q[:, self.mod_ids]
        q_ij = 0.5 * (q_node.unsqueeze(2) + q_node.unsqueeze(1))
        diff = torch.abs(x_adj.unsqueeze(2) - x_adj.unsqueeze(1))
        A = torch.exp(-self.lambda_adj * diff * (x.new_tensor(2.0) - q_ij))

        eye = torch.eye(N, device=x.device, dtype=x.dtype).unsqueeze(0)
        A = A * (1.0 - eye)

        if self.top_k is not None and self.top_k < N:
            _, idx = torch.topk(A, k=self.top_k, dim=-1)
            mask = torch.zeros_like(A)
            mask.scatter_(-1, idx, 1.0)
            A = A * mask
        return A

    def _normalize_for_message_passing(self, A):
        N = A.size(1)
        eye = torch.eye(N, device=A.device, dtype=A.dtype).unsqueeze(0)
        alpha = (A + eye).float()
        alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return alpha.to(A.dtype)

    def forward(self, fd, fl, fp):
        if fd.dim() != 2 or fl.dim() != 2 or fp.dim() != 2:
            raise ValueError("fd, fl, and fp must be 2D tensors: (B, feat_dim)")
        if fd.size(1) != self.feat_dim or fl.size(1) != self.feat_dim or fp.size(1) != self.feat_dim:
            raise ValueError(
                f"Expected feature size {self.feat_dim}, "
                f"got {fd.size(1)}, {fl.size(1)}, {fp.size(1)}"
            )

        x = torch.cat([fd, fl, fp], dim=1)  # (B, 96) if feat_dim=32
        B = x.size(0)

        q_rel = self.rel_head(x)            # (B, 3)
        A = self._build_adjacency(x, q_rel) # (B, 96, 96)
        alpha = self._normalize_for_message_passing(A)

        mod = self.mod_onehot.to(device=x.device, dtype=x.dtype).unsqueeze(0).expand(B, -1, -1)
        h = self.node_lift(torch.cat([x.unsqueeze(-1), mod], dim=-1))

        # Pure GNN fusion: no MLP branch, no output gate, no message-passing gate.
        m = torch.matmul(alpha, self.gcn(h))
        h = self.ln(h + F.relu(m))

        fd_pool = h[:, :self.feat_dim].mean(dim=1)
        fl_pool = h[:, self.feat_dim:2 * self.feat_dim].mean(dim=1)
        fp_pool = h[:, 2 * self.feat_dim:].mean(dim=1)
        z = self.out_proj(torch.cat([fd_pool, fl_pool, fp_pool], dim=1))

        self.last_H = h
        self.last_A = A
        self.last_alpha = alpha
        self.last_q = q_rel
        return z


class AttentionGraphFusion(nn.Module):
    def __init__(self, z_dim=64, feat_dim=32, node_dim=32, top_k=12):
        super().__init__()
        self.z_dim = int(z_dim)
        self.feat_dim = int(feat_dim)
        self.node_dim = int(node_dim)
        self.top_k = top_k

        self.num_modalities = 3
        self.num_nodes = 3 * self.feat_dim

        mod_ids = torch.cat([
            torch.zeros(self.feat_dim, dtype=torch.long),
            torch.ones(self.feat_dim, dtype=torch.long),
            2 * torch.ones(self.feat_dim, dtype=torch.long),
        ])
        self.register_buffer("mod_ids", mod_ids)
        self.register_buffer("mod_onehot", F.one_hot(mod_ids, num_classes=3).float())

        self.node_lift = nn.Sequential(
            nn.Linear(1 + 3, self.node_dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm(self.node_dim),
        )

        self.q_proj = nn.Linear(self.node_dim, self.node_dim, bias=False)
        self.k_proj = nn.Linear(self.node_dim, self.node_dim, bias=False)
        self.v_proj = nn.Linear(self.node_dim, self.node_dim, bias=False)

        self.ln = nn.LayerNorm(self.node_dim)

        self.out_proj = nn.Sequential(
            nn.LayerNorm(3 * self.node_dim),
            nn.Linear(3 * self.node_dim, self.z_dim),
            nn.ReLU(inplace=True),
        )

        self.last_H = None
        self.last_A = None
        self.last_alpha = None

    def _attention_adj(self, h):
        B, N, D = h.shape

        q = self.q_proj(h)
        k = self.k_proj(h)

        # keep attention scores in fp32 to avoid fp16 overflow with masking
        scores = (torch.matmul(q, k.transpose(1, 2)) / (D ** 0.5)).float()

        # cross-modal edges + self-loop only
        cross = self.mod_ids[:, None] != self.mod_ids[None, :]
        eye = torch.eye(N, device=h.device, dtype=torch.bool)
        mask = (cross | eye).unsqueeze(0)

        neg = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~mask, neg)

        if self.top_k is not None and self.top_k < N:
            _, idx = torch.topk(scores, k=self.top_k, dim=-1)
            top_mask = torch.zeros_like(scores, dtype=torch.bool)
            top_mask.scatter_(-1, idx, True)
            scores = scores.masked_fill(~top_mask, neg)

        alpha = torch.softmax(scores, dim=-1).to(h.dtype)
        return alpha

    def forward(self, fd, fl, fp):
        x = torch.cat([fd, fl, fp], dim=1)
        B = x.size(0)

        mod = self.mod_onehot.to(x.device, x.dtype).unsqueeze(0).expand(B, -1, -1)
        h = self.node_lift(torch.cat([x.unsqueeze(-1), mod], dim=-1))

        alpha = self._attention_adj(h)

        m = torch.matmul(alpha, self.v_proj(h))
        h = self.ln(h + F.relu(m))

        fd_pool = h[:, :self.feat_dim].mean(dim=1)
        fl_pool = h[:, self.feat_dim:2 * self.feat_dim].mean(dim=1)
        fp_pool = h[:, 2 * self.feat_dim:].mean(dim=1)

        z = self.out_proj(torch.cat([fd_pool, fl_pool, fp_pool], dim=1))

        self.last_H = h
        self.last_A = alpha
        self.last_alpha = alpha

        return z