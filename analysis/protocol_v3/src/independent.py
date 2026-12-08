"""Independent per-section GraphSAGE under unified v3 frozen graph.

No MNN anchors and no cross-section objective: the only shared information is
the donor-first depth axis used to define Auto groups at EVALUATION time.
Training uses expression PCA + stable-ID union graph only.
"""
from __future__ import annotations

import hashlib
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluate import conditional_trigger  # noqa: F401  (single source of truth)
from model import DEVICE, SpatialEncoder


def section_seed(base_seed: int, section_id: int) -> int:
    """Historical role-independent per-section seed rule, preserved verbatim."""
    h = int(hashlib.sha256(str(section_id).encode()).hexdigest()[:8], 16) % 1000000
    return int(base_seed + h)


def train_independent(data: dict, cfg: dict, seed: int, epochs: int | None = None):
    """Single-section modularity GraphSAGE. Labels never enter this function."""
    g = cfg["graphsage"]
    # seedfix BEFORE any parameter construction
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    X = data["X"].to(DEVICE)
    A_norm = data["A_norm"].to(DEVICE)
    A_t = data["A_tensor"].to(DEVICE)
    B = data["B"].to(DEVICE)
    total = float(data["total_edge_weight"])

    encoder = SpatialEncoder(int(g["input_dim"]), int(g["hidden_dim"]), int(g["output_dim"])).to(DEVICE)
    mu = nn.Parameter(torch.randn(int(g["n_communities"]), int(g["output_dim"]), device=DEVICE))
    nn.init.xavier_uniform_(mu)
    opt = torch.optim.Adam(list(encoder.parameters()) + [mu],
                           lr=float(g["lr"]), weight_decay=float(g["weight_decay"]))
    n_epochs = int(epochs if epochs is not None else cfg["pilot"]["epochs"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    thr = float(g["confidence_mask_threshold"])
    history = []
    for step in range(1, n_epochs + 1):
        opt.zero_grad()
        H = encoder(A_norm, X)
        R = F.softmax(F.normalize(H, dim=1) @ F.normalize(mu, dim=1).T / float(g["temperature"]), dim=1)
        # identical within-section modularity objective to train_paired's domain term
        domain = -(R * (B @ R)).sum() / (total + 1e-12)
        entropy = -(R * torch.log(R + 1e-8)).sum(dim=1).mean()
        conf = R.max(dim=1).values.detach()
        mask = (conf > thr).float().unsqueeze(1)
        smooth = R * mask
        lap = (torch.sparse.mm(A_t, smooth) - smooth).square().sum() if A_t.is_sparse \
            else (A_t @ smooth - smooth).square().sum()
        loss = float(g["lambda_domain"]) * domain + float(g["lambda_entropy"]) * entropy \
            + float(g["lambda_laplacian"]) * lap
        loss.backward()
        nn.utils.clip_grad_norm_(list(encoder.parameters()) + [mu], max_norm=float(g["grad_clip"]))
        opt.step()
        sched.step()
        if step % 100 == 0 or step == n_epochs:
            history.append({"epoch": step, "loss": float(loss.item()),
                            "domain": float(domain.item()), "entropy": float(entropy.item()),
                            "laplacian": float(lap.item())})
    encoder.eval()
    with torch.no_grad():
        H = encoder(A_norm, X).detach().cpu().numpy().astype(np.float64)
    return {"H": H, "history": history, "model": encoder, "epochs": n_epochs,
            "device": str(DEVICE), "seed": int(seed),
            "cross_section_objective": False, "anchors_used": False}


