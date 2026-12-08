"""Paired-joint GraphSAGE copied from run_rotation.py, parameterised by config."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GraphSAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, use_activation: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_dim * 2, out_dim, bias=False)
        self.use_activation = use_activation

    def forward(self, A_norm: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        H_cat = torch.cat([H, A_norm @ H], dim=1)
        out = self.linear(H_cat)
        return F.leaky_relu(out, 0.2) if self.use_activation else out


class SpatialEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.gcn1 = GraphSAGELayer(input_dim, hidden_dim, True)
        self.gcn2 = GraphSAGELayer(hidden_dim, output_dim, False)

    def forward(self, A_norm: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        return self.gcn2(A_norm, self.gcn1(A_norm, X))


class SoftAssignment(nn.Module):
    def __init__(self, temperature: float):
        super().__init__()
        self.temperature = temperature

    def forward(self, H: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        return F.softmax(F.normalize(H, dim=1) @ F.normalize(mu, dim=1).T / self.temperature, dim=1)


class CommunityCenter(nn.Module):
    def forward(self, H: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        return (R.T @ H) / R.sum(dim=0).clamp(min=1e-12).unsqueeze(1)


class ModularityLoss(nn.Module):
    def forward(self, R: torch.Tensor, B: torch.Tensor, total_edge_weight: float) -> torch.Tensor:
        return -(R * (B @ R)).sum() / (total_edge_weight + 1e-12)


class CHNA_ST_Model(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        g = cfg["graphsage"]
        self.n_communities = int(g["n_communities"])
        self.output_dim = int(g["output_dim"])
        self.temperature = float(g["temperature"])
        self.lambda_entropy = float(g["lambda_entropy"])
        self.lambda_balance = float(g["lambda_balance"])
        self.lambda_cst_entropy = float(g["lambda_cst_entropy"])
        self.lambda_mu_align = float(g["lambda_mu_align"])
        self.encoder_s = SpatialEncoder(int(g["input_dim"]), int(g["hidden_dim"]), int(g["output_dim"]))
        if g["shared_encoder"]:
            self.encoder_t = self.encoder_s
        else:
            self.encoder_t = SpatialEncoder(int(g["input_dim"]), int(g["hidden_dim"]), int(g["output_dim"]))
        self.soft_assign = SoftAssignment(self.temperature)
        self.center_update = CommunityCenter()
        self.domain_loss_fn = ModularityLoss()
        self.mu_s = nn.Parameter(torch.randn(self.n_communities, self.output_dim))
        nn.init.xavier_uniform_(self.mu_s)
        self.mu_t = nn.Parameter(torch.randn(self.n_communities, self.output_dim))
        nn.init.xavier_uniform_(self.mu_t)
        k = self.n_communities
        self.C_st_raw = nn.Parameter(torch.eye(k) * 1.0)
        self.C_ts_raw = nn.Parameter(torch.eye(k) * 1.0)

    def get_C_st(self): return F.softmax(self.C_st_raw, dim=1)
    def get_C_ts(self): return F.softmax(self.C_ts_raw, dim=1)

    def _anchor_loss(self, H_s, H_t, anchor_pairs):
        if anchor_pairs.shape[0] == 0:
            return torch.tensor(0.0, device=H_s.device)
        return (H_s[anchor_pairs[:, 0]] - H_t[anchor_pairs[:, 1]]).norm(p=2, dim=1).mean()

    def _community_loss(self, mu_s, mu_t, C_st, C_ts):
        mu_s_n, mu_t_n = F.normalize(mu_s, dim=1), F.normalize(mu_t, dim=1)
        cos = mu_s_n @ mu_t_n.T
        exp_cos = torch.exp(cos)
        loss_st = -torch.log((C_st * exp_cos).sum(dim=1) / (exp_cos.sum(dim=1) + 1e-8)).mean()
        loss_ts = -torch.log((C_ts * exp_cos.T).sum(dim=1) / (exp_cos.T.sum(dim=1) + 1e-8)).mean()
        return (loss_st + loss_ts) / 2.0

    def _entropy_loss(self, R):
        return self.lambda_entropy * (-(R * torch.log(R + 1e-8)).sum(dim=1).mean())

    def _balance_loss(self, R):
        return self.lambda_balance * R.sum(dim=0).var()

    def _cst_entropy(self, C):
        return self.lambda_cst_entropy * (C * torch.log(C + 1e-8)).sum()

    def _mu_align(self, mu_s, mu_t, C_st):
        return self.lambda_mu_align * (mu_s.T @ C_st - mu_t.T).norm(p="fro") ** 2

    def forward_dual_slice(self, A_s, X_s, B_s, tw_s, A_t, X_t, B_t, tw_t, anchor):
        H_s = self.encoder_s(A_s, X_s)
        H_t = self.encoder_t(A_t, X_t)
        R_s = self.soft_assign(H_s, self.mu_s)
        R_t = self.soft_assign(H_t, self.mu_t)
        mu_s = self.center_update(H_s, R_s)
        mu_t = self.center_update(H_t, R_t)
        dom_s = self.domain_loss_fn(R_s, B_s, tw_s)
        dom_t = self.domain_loss_fn(R_t, B_t, tw_t)
        C_st, C_ts = self.get_C_st(), self.get_C_ts()
        return {
            "H_s": H_s, "H_t": H_t, "R_s": R_s, "R_t": R_t,
            "loss_domain_s": dom_s, "loss_domain_t": dom_t,
            "loss_anchor": self._anchor_loss(H_s, H_t, anchor),
            "loss_community": self._community_loss(mu_s, mu_t, C_st, C_ts),
            "loss_entropy_s": self._entropy_loss(R_s), "loss_entropy_t": self._entropy_loss(R_t),
            "loss_balance_s": self._balance_loss(R_s), "loss_balance_t": self._balance_loss(R_t),
            "loss_cst_entropy": self._cst_entropy(C_st),
            "loss_mu_align": self._mu_align(mu_s, mu_t, C_st),
        }


def compute_norm_adj(A: np.ndarray) -> np.ndarray:
    n = A.shape[0]
    A_tilde = A + np.eye(n)
    deg = A_tilde.sum(axis=1)
    inv = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    return np.diag(inv) @ A_tilde @ np.diag(inv)


def prepare_slice(x_pca: np.ndarray, A: np.ndarray):
    deg = A.sum(axis=1)
    total = 0.5 * float(np.sum(deg))
    A_norm = compute_norm_adj(A)
    B = A - np.outer(deg, deg) / (2.0 * total + 1e-12)
    return {
        "X": torch.tensor(np.asarray(x_pca, dtype=np.float32), dtype=torch.float32),
        "A_norm": torch.tensor(A_norm, dtype=torch.float32),
        "B": torch.tensor(B, dtype=torch.float32),
        "A_tensor": torch.tensor(A, dtype=torch.float32),
        "total_edge_weight": total,
    }


def generate_anchors_mnn(data_s: dict, data_t: dict, cfg: dict) -> torch.Tensor:
    m = cfg["mnn"]
    X_s = F.normalize(data_s["X"], p=2, dim=1)
    X_t = F.normalize(data_t["X"], p=2, dim=1)
    cos = X_s @ X_t.T
    n_s, n_t = cos.shape
    n_anchors = max(int(m["min_anchors"]), int(n_s * float(m["top_pct"])))
    k = int(m["k_nn"])
    _, top_st = torch.topk(cos, k=k, dim=1)
    _, top_ts = torch.topk(cos.t(), k=k, dim=1)
    pairs = []
    for i in range(n_s):
        for jj in range(k):
            j = top_st[i, jj].item()
            if i in top_ts[j].tolist():
                pairs.append((i, j, cos[i, j].item()))
    if not pairs:
        flat = np.argpartition(-cos.flatten(), k - 1)[:k]
        for idx in flat:
            i, j = int(idx) // n_t, int(idx) % n_t
            pairs.append((i, j, float(cos[i, j].item())))
    pairs.sort(key=lambda x: x[2], reverse=True)
    pairs = pairs[:n_anchors * 3]
    return torch.tensor([(i, j) for i, j, _ in pairs], dtype=torch.long)


def train_paired(data_s: dict, data_t: dict, anchor: torch.Tensor, cfg: dict, seed: int):
    g = cfg["graphsage"]
    # UNIFIED V3 seedfix: all RNGs are seeded BEFORE any model construction or
    # parameter initialisation. Historical v2 omitted random.seed here.
    import random
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    model = CHNA_ST_Model(cfg).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=float(g["lr"]), weight_decay=float(g["weight_decay"]))
    epochs = int(cfg["pilot"]["epochs"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    A_s, X_s, B_s = data_s["A_norm"].to(DEVICE), data_s["X"].to(DEVICE), data_s["B"].to(DEVICE)
    A_t, X_t, B_t = data_t["A_norm"].to(DEVICE), data_t["X"].to(DEVICE), data_t["B"].to(DEVICE)
    As_d, At_d = data_s["A_tensor"].to(DEVICE), data_t["A_tensor"].to(DEVICE)
    anchor = anchor.to(DEVICE)
    thr = float(g["confidence_mask_threshold"])
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        o = model.forward_dual_slice(A_s, X_s, B_s, data_s["total_edge_weight"],
                                     A_t, X_t, B_t, data_t["total_edge_weight"], anchor)
        loss = (float(g["lambda_domain"]) * (o["loss_domain_s"] + o["loss_domain_t"])
                + float(g["lambda_anchor"]) * o["loss_anchor"]
                + float(g["lambda_community"]) * o["loss_community"]
                + o["loss_entropy_s"] + o["loss_entropy_t"]
                + o["loss_balance_s"] + o["loss_balance_t"]
                + o["loss_cst_entropy"] + o["loss_mu_align"])
        mask_s = (o["R_s"].max(dim=1).values.detach() > thr).float().unsqueeze(1)
        mask_t = (o["R_t"].max(dim=1).values.detach() > thr).float().unsqueeze(1)
        smooth_s = (As_d @ (o["R_s"] * mask_s) - o["R_s"] * mask_s).norm(p=2) ** 2
        smooth_t = (At_d @ (o["R_t"] * mask_t) - o["R_t"] * mask_t).norm(p=2) ** 2
        loss = loss + float(g["lambda_laplacian"]) * (smooth_s + smooth_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(g["grad_clip"]))
        opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        o = model.forward_dual_slice(A_s, X_s, B_s, data_s["total_edge_weight"],
                                     A_t, X_t, B_t, data_t["total_edge_weight"], anchor)
    return {
        "H_s": o["H_s"].cpu().numpy(),
        "H_t": o["H_t"].cpu().numpy(),
        "model": model,
        "epochs": epochs,
        "device": str(DEVICE),
    }
