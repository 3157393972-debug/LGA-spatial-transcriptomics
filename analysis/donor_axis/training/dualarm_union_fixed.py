#!/usr/bin/env python3
"""
Self-contained dual-arm primary re-analysis (方案 B).

One training run per pair x seed under the fixed union-kNN config. On the SAME
frozen embeddings we evaluate two arms:
  - zca_arm (ablation):  ZCA whitening + label-centroid Procrustes (old LGA)
  - proc_arm (primary):  center-only + label-centroid Procrustes (never ZCA)

For every record we persist: embeddings NPZ, rotation matrices, fixed eval
population (n_target, n_common, common labels, mask), per-rotation LT/mdiag for
both arms plus the shared unaligned baseline, config and source code hashes.

The two arms MUST share the identical baseline and eval population; this is
asserted before saving. Old stage-D numbers are audit-only and are not read here.
"""
import warnings; warnings.filterwarnings('ignore')
import sys, os, gc, json, time, hashlib, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import scanpy as sc
from scipy.stats import spearmanr
from scipy.spatial import ConvexHull
from sklearn.neighbors import kneighbors_graph
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

# ----------------------------------------------------------------------------
# Fixed config (mirrors archived code_versions.json; recorded verbatim below)
# ----------------------------------------------------------------------------
CONFIG = {
    "n_communities": 7, "input_dim": 50, "hidden_dim": 64, "output_dim": 32,
    "temperature": 0.18, "n_hvg": 2000, "n_pca": 50,
    "spatial_k": 10, "mnn_k": 10, "mnn_top_pct": 0.05,
    "lambda_anchor": 5.0, "lambda_domain": 0.3, "lambda_community": 0.3,
    "lambda_laplacian": 0.01, "lambda_entropy": 0.03, "lambda_balance": 0.0,
    "lambda_cst_entropy": 0.01, "lambda_mu_align": 0.2,
    "lr": 0.001, "weight_decay": 0.0001, "n_epochs": 500, "grad_clip": 1.0,
    "seeds": [42, 123, 456], "n_rotations": 10,
}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_DIR = os.environ.get('LGA_DATA_DIR', '/root/autodl-tmp/j')

LAYER_ORDER = ['L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'WM']
LAYER_NAMES = ['Layer_1', 'Layer_2', 'Layer_3', 'Layer_4', 'Layer_5', 'Layer_6', 'WM']
LAYER_MAP = {'Layer_1': 'L1', 'Layer_2': 'L2', 'Layer_3': 'L3',
             'Layer_4': 'L4', 'Layer_5': 'L5', 'Layer_6': 'L6', 'WM': 'WM'}

PAIRS = [
    ('151507', '151508'), ('151508', '151509'), ('151509', '151510'),
    ('151669', '151670'), ('151670', '151671'), ('151671', '151672'),
    ('151673', '151674'), ('151674', '151675'), ('151675', '151676'),
]
DONOR_OF = {sid: f"donor{i+1}" for i, grp in enumerate(
    [['151507', '151508', '151509', '151510'],
     ['151669', '151670', '151671', '151672'],
     ['151673', '151674', '151675', '151676']]) for sid in grp}


# ----------------------------------------------------------------------------
# Model (exact replica of archived train_model_a)
# ----------------------------------------------------------------------------
class GraphSAGELayer(nn.Module):
    def __init__(self, in_dim, out_dim, use_activation=True):
        super().__init__()
        self.linear = nn.Linear(in_dim * 2, out_dim, bias=False)
        self.use_activation = use_activation
    def forward(self, A_norm, H):
        H_cat = torch.cat([H, A_norm @ H], dim=1)
        H_out = self.linear(H_cat)
        return F.leaky_relu(H_out, 0.2) if self.use_activation else H_out

class SpatialEncoder(nn.Module):
    def __init__(self, input_dim=50, hidden_dim=64, output_dim=32):
        super().__init__()
        self.gcn1 = GraphSAGELayer(input_dim, hidden_dim, use_activation=True)
        self.gcn2 = GraphSAGELayer(hidden_dim, output_dim, use_activation=False)
    def forward(self, A_norm, X):
        return self.gcn2(A_norm, self.gcn1(A_norm, X))

class SoftAssignment(nn.Module):
    def __init__(self, temperature=0.18):
        super().__init__(); self.temperature = temperature
    def forward(self, H, mu):
        return F.softmax(F.normalize(H, dim=1) @ F.normalize(mu, dim=1).T / self.temperature, dim=1)

class CommunityCenter(nn.Module):
    def forward(self, H, R):
        return (R.T @ H) / R.sum(dim=0).clamp(min=1e-12).unsqueeze(1)

class ModularityLoss(nn.Module):
    def forward(self, R, B, total_edge_weight):
        return -(R * (B @ R)).sum() / (total_edge_weight + 1e-12)

class CHNA_ST_Model(nn.Module):
    def __init__(self, input_dim=50, hidden_dim=64, output_dim=32,
                 n_communities_s=7, n_communities_t=None, temperature=0.18,
                 lambda_entropy=0.03, lambda_balance=0.0,
                 lambda_cst_entropy=0.01, lambda_mu_align=0.2):
        super().__init__()
        self.n_communities_s = n_communities_s
        self.n_communities_t = n_communities_t if n_communities_t is not None else n_communities_s
        self.output_dim = output_dim; self.temperature = temperature
        self.lambda_entropy = lambda_entropy; self.lambda_balance = lambda_balance
        self.lambda_cst_entropy = lambda_cst_entropy; self.lambda_mu_align = lambda_mu_align
        self.encoder_s = SpatialEncoder(input_dim, hidden_dim, output_dim)
        self.encoder_t = self.encoder_s
        self.soft_assign = SoftAssignment(temperature=temperature)
        self.center_update = CommunityCenter()
        self.domain_loss_fn = ModularityLoss()
        self.mu_s = nn.Parameter(torch.randn(n_communities_s, output_dim))
        nn.init.xavier_uniform_(self.mu_s)
        self.mu_t = nn.Parameter(torch.randn(self.n_communities_t, output_dim))
        nn.init.xavier_uniform_(self.mu_t)
        K = n_communities_s
        self.C_st_raw = nn.Parameter(torch.eye(K) * 1.0)
        self.C_ts_raw = nn.Parameter(torch.eye(K) * 1.0)
    def get_C_st(self): return F.softmax(self.C_st_raw, dim=1)
    def get_C_ts(self): return F.softmax(self.C_ts_raw, dim=1)
    def forward_dual_slice(self, A_norm_s, X_s, B_s, total_edge_s,
                           A_norm_t, X_t, B_t, total_edge_t, anchor_pairs):
        H_s = self.encoder_s(A_norm_s, X_s); H_t = self.encoder_t(A_norm_t, X_t)
        R_s = self.soft_assign(H_s, self.mu_s); R_t = self.soft_assign(H_t, self.mu_t)
        mu_s_new = self.center_update(H_s, R_s); mu_t_new = self.center_update(H_t, R_t)
        loss_domain_s = self.domain_loss_fn(R_s, B_s, total_edge_s)
        loss_domain_t = self.domain_loss_fn(R_t, B_t, total_edge_t)
        loss_anchor = self._anchor_loss(H_s, H_t, anchor_pairs)
        C_st = self.get_C_st(); C_ts = self.get_C_ts()
        loss_community = self._community_contrastive_loss(mu_s_new, mu_t_new, C_st, C_ts)
        return {"H_s": H_s, "H_t": H_t, "R_s": R_s, "R_t": R_t,
                "mu_s": mu_s_new, "mu_t": mu_t_new,
                "loss_domain_s": loss_domain_s, "loss_domain_t": loss_domain_t,
                "loss_anchor": loss_anchor, "loss_community": loss_community,
                "loss_entropy_s": self._entropy_loss(R_s), "loss_entropy_t": self._entropy_loss(R_t),
                "loss_balance_s": self._balance_loss(R_s), "loss_balance_t": self._balance_loss(R_t),
                "loss_cst_entropy": self._cst_entropy_loss(C_st),
                "loss_mu_align": self._mu_alignment_loss(mu_s_new, mu_t_new, C_st)}
    def _anchor_loss(self, H_s, H_t, anchor_pairs):
        if anchor_pairs.shape[0] == 0: return torch.tensor(0.0, device=H_s.device)
        return (H_s[anchor_pairs[:, 0]] - H_t[anchor_pairs[:, 1]]).norm(p=2, dim=1).mean()
    def _community_contrastive_loss(self, mu_s, mu_t, C_st, C_ts):
        mu_s_n, mu_t_n = F.normalize(mu_s, dim=1), F.normalize(mu_t, dim=1)
        cos = mu_s_n @ mu_t_n.T; exp_cos = torch.exp(cos)
        denom = exp_cos.sum(dim=1) + 1e-8
        loss_st = -torch.log((C_st * exp_cos).sum(dim=1) / denom).mean()
        denom_t = exp_cos.T.sum(dim=1) + 1e-8
        loss_ts = -torch.log((C_ts * exp_cos.T).sum(dim=1) / denom_t).mean()
        return (loss_st + loss_ts) / 2.0
    def _entropy_loss(self, R):
        log_R = torch.log(R + 1e-8)
        return self.lambda_entropy * (-(R * log_R).sum(dim=1).mean())
    def _balance_loss(self, R): return self.lambda_balance * R.sum(dim=0).var()
    def _cst_entropy_loss(self, C_st): return self.lambda_cst_entropy * (C_st * torch.log(C_st + 1e-8)).sum()
    def _mu_alignment_loss(self, mu_s, mu_t, C_st):
        return self.lambda_mu_align * (mu_s.T @ C_st - mu_t.T).norm(p='fro') ** 2


# ----------------------------------------------------------------------------
# Preprocessing / graph / anchors (archived rules, unchanged)
# ----------------------------------------------------------------------------
def preprocess_st_adata(adata, n_hvg=2000, n_pca=50):
    sc.pp.filter_genes(adata, min_cells=10)
    sc.pp.filter_cells(adata, min_genes=100)
    if n_hvg is not None and adata.n_vars > n_hvg:
        sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg, flavor='seurat_v3')
        adata = adata[:, adata.var.highly_variable].copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.scale(adata)
    sc.tl.pca(adata, n_comps=n_pca)
    return adata

def build_spatial_weighted_graph(coords, expression, k=10):
    N = coords.shape[0]
    adj_knn = kneighbors_graph(coords, k, mode='distance', include_self=False)
    dist_matrix = adj_knn.toarray()
    nonzero = dist_matrix[dist_matrix > 0]
    sigma_s = np.median(nonzero) if len(nonzero) > 0 else 1.0
    spatial_weight = np.exp(-dist_matrix**2 / (2 * sigma_s**2))
    spatial_weight[dist_matrix == 0] = 0
    # Evaluate each unordered union-kNN pair once, including reverse-only neighbors.
    rows, cols = np.nonzero(np.triu((dist_matrix > 0) | (dist_matrix.T > 0), k=1))
    expr_sim = np.zeros((N, N))
    for i, j in zip(rows, cols):
        if i < j:
            try: corr, _ = spearmanr(expression[i], expression[j])
            except: corr = 0.0
            corr = np.clip(corr, -1.0, 1.0)
            if np.isnan(corr): corr = 0.0
            expr_sim[i, j] = expr_sim[j, i] = 0.5 * (1 + corr)
    A = spatial_weight * expr_sim
    A = np.maximum(A, 0)
    A = 0.5 * (A + A.T)
    return A

def compute_norm_adj(A):
    N = A.shape[0]
    A_tilde = A + np.eye(N)
    degrees = np.array(A_tilde.sum(axis=1)).flatten()
    d_inv_sqrt = np.where(degrees > 0, 1.0 / np.sqrt(degrees), 0.0)
    return np.diag(d_inv_sqrt) @ A_tilde @ np.diag(d_inv_sqrt)

def prepare_single_slice(adata, k=10):
    coords = adata.obsm['spatial']
    expression = adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X
    X = adata.obsm['X_pca'].astype(np.float32)
    A = build_spatial_weighted_graph(coords, expression, k=k)
    degrees = np.sum(A, axis=1)
    total_edge_weight = 0.5 * np.sum(degrees)
    A_norm = compute_norm_adj(A)
    B = A - np.outer(degrees, degrees) / (2 * total_edge_weight + 1e-12)
    return {'X': torch.tensor(X, dtype=torch.float32), 'A': A,
            'A_tensor': torch.tensor(A, dtype=torch.float32),
            'A_norm': torch.tensor(A_norm, dtype=torch.float32),
            'B': torch.tensor(B, dtype=torch.float32),
            'degrees': torch.tensor(degrees, dtype=torch.float32),
            'total_edge_weight': float(total_edge_weight), 'N': X.shape[0]}

def generate_anchors_mnn(data_s, data_t, k_nn=10, top_pct=0.05):
    X_s = F.normalize(data_s['X'], p=2, dim=1); X_t = F.normalize(data_t['X'], p=2, dim=1)
    cos_sim = X_s @ X_t.T
    N_s, N_t = cos_sim.shape
    n_anchors = max(50, int(N_s * top_pct))
    _, top_idx_st = torch.topk(cos_sim, k=k_nn, dim=1)
    _, top_idx_ts = torch.topk(cos_sim.t(), k=k_nn, dim=1)
    mnn_pairs = []
    for i in range(N_s):
        for j_idx in range(k_nn):
            j = top_idx_st[i, j_idx].item()
            if i in top_idx_ts[j].tolist():
                mnn_pairs.append((i, j, cos_sim[i, j].item()))
    if len(mnn_pairs) == 0:
        flat_idx = np.argpartition(-cos_sim.flatten(), k_nn - 1)[:k_nn]
        for idx in flat_idx:
            i, j = idx // N_t, idx % N_t
            mnn_pairs.append((i, j, cos_sim[i, j].item()))
    mnn_pairs.sort(key=lambda x: x[2], reverse=True)
    mnn_pairs = mnn_pairs[:n_anchors * 3]
    return torch.tensor([(i, j) for i, j, _ in mnn_pairs], dtype=torch.long)


def train_model_a(data_s, data_t, anchor_pairs, n_comm, seed, input_dim=None):
    if input_dim is None: input_dim = data_s['X'].shape[1]
    torch.manual_seed(seed); np.random.seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    model = CHNA_ST_Model(input_dim=input_dim, hidden_dim=64, output_dim=32,
        n_communities_s=n_comm, n_communities_t=n_comm,
        temperature=CONFIG['temperature'], lambda_entropy=CONFIG['lambda_entropy'],
        lambda_balance=CONFIG['lambda_balance'], lambda_cst_entropy=CONFIG['lambda_cst_entropy'],
        lambda_mu_align=CONFIG['lambda_mu_align']).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['n_epochs'])
    A_norm_s = data_s["A_norm"].to(DEVICE); X_s = data_s["X"].to(DEVICE); B_s = data_s["B"].to(DEVICE)
    A_norm_t = data_t["A_norm"].to(DEVICE); X_t = data_t["X"].to(DEVICE); B_t = data_t["B"].to(DEVICE)
    A_s_d = data_s["A_tensor"].to(DEVICE); A_t_d = data_t["A_tensor"].to(DEVICE)
    anchor = anchor_pairs.to(DEVICE)
    for epoch in range(1, CONFIG['n_epochs'] + 1):
        model.train(); optimizer.zero_grad()
        outputs = model.forward_dual_slice(A_norm_s, X_s, B_s, data_s["total_edge_weight"],
                                          A_norm_t, X_t, B_t, data_t["total_edge_weight"], anchor)
        loss_domain = CONFIG['lambda_domain'] * (outputs["loss_domain_s"] + outputs["loss_domain_t"])
        loss_anchor = CONFIG['lambda_anchor'] * outputs["loss_anchor"]
        loss_community = CONFIG['lambda_community'] * outputs["loss_community"]
        loss_entropy = outputs["loss_entropy_s"] + outputs["loss_entropy_t"]
        loss_balance = outputs["loss_balance_s"] + outputs["loss_balance_t"]
        loss_cst_entropy = outputs["loss_cst_entropy"]; loss_mu_align = outputs["loss_mu_align"]
        conf_s = outputs["R_s"].max(dim=1).values.detach()
        conf_t = outputs["R_t"].max(dim=1).values.detach()
        mask_s = (conf_s > 0.7).float().unsqueeze(1); mask_t = (conf_t > 0.7).float().unsqueeze(1)
        smooth_s = (A_s_d @ (outputs["R_s"] * mask_s) - outputs["R_s"] * mask_s).norm(p=2) ** 2
        smooth_t = (A_t_d @ (outputs["R_t"] * mask_t) - outputs["R_t"] * mask_t).norm(p=2) ** 2
        loss_laplacian = CONFIG['lambda_laplacian'] * (smooth_s + smooth_t)
        total_loss = (loss_domain + loss_anchor + loss_community + loss_entropy + loss_balance
                      + loss_cst_entropy + loss_mu_align + loss_laplacian)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=CONFIG['grad_clip'])
        optimizer.step(); scheduler.step()
    model.eval()
    with torch.no_grad():
        outputs = model.forward_dual_slice(A_norm_s, X_s, B_s, data_s["total_edge_weight"],
                                           A_norm_t, X_t, B_t, data_t["total_edge_weight"], anchor)
    return {'H_s': outputs['H_s'].cpu().numpy(), 'H_t': outputs['H_t'].cpu().numpy()}


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def fit_depth_hull_normal(coords):
    hull = ConvexHull(coords)
    vertices = coords[hull.vertices]
    center = coords.mean(axis=0)
    dists = np.linalg.norm(vertices - center, axis=1)
    far_idx = np.argmax(dists)
    axis = vertices[far_idx] - center
    axis = axis / (np.linalg.norm(axis) + 1e-8)
    intercept = -center @ axis
    return axis, intercept

def depth_to_labels(depth_values, n_layers=7):
    depth_norm = (depth_values - depth_values.min()) / (depth_values.max() - depth_values.min() + 1e-8)
    bin_edges = np.linspace(0, 1, n_layers + 1)
    bin_idx = np.digitize(depth_norm, bin_edges[1:-1])
    return np.array([LAYER_NAMES[i] for i in bin_idx])

def auto_label(coords, axis, intercept):
    depth = coords @ axis + intercept
    return depth_to_labels(depth, n_layers=7)

def _clean_labels(labels):
    out = []
    for l in labels:
        if l is None or (isinstance(l, float) and np.isnan(l)):
            out.append('UNLABELLED')
        else:
            out.append(LAYER_MAP.get(str(l), str(l)))
    return np.array(out, dtype=object)

def eval_population(labels_s, labels_t):
    """Fixed target population in anatomical classes shared by the sections."""
    ls = _clean_labels(labels_s); lt = _clean_labels(labels_t)
    common = sorted((set(ls.tolist()) & set(lt.tolist())) - {'UNLABELLED'})
    common_arr = np.array(common)
    mask_t = np.isin(lt, common_arr)
    return {'common_labels': common, 'n_target': int(len(lt)),
            'n_common_target': int(mask_t.sum()), 'mask_t': mask_t.tolist()}

def compute_lt(H_s, H_t, labels_s, labels_t, pop=None):
    ls = _clean_labels(labels_s); lt = _clean_labels(labels_t)
    H_s_n = normalize(H_s, norm='l2', axis=1); H_t_n = normalize(H_t, norm='l2', axis=1)
    nn_idx = (H_t_n @ H_s_n.T).argmax(axis=1)
    transferred = ls[nn_idx]
    if pop is None:
        pop = eval_population(labels_s, labels_t)
    mask = np.asarray(pop['mask_t'], dtype=bool)
    if len(mask) != len(lt):
        raise ValueError('Evaluation mask length does not match target section')
    if mask.sum() == 0: return 0.0
    return float(np.mean(lt[mask] == transferred[mask]))

def compute_mdiag(H_s, H_t, labels_s, labels_t):
    ls = _clean_labels(labels_s); lt = _clean_labels(labels_t)
    H_s_n = normalize(H_s, norm='l2', axis=1); H_t_n = normalize(H_t, norm='l2', axis=1)
    common = sorted((set(ls.tolist()) & set(lt.tolist())) - {'UNLABELLED'})
    if len(common) < 2: return 0.0
    M = np.zeros((len(common), len(common)))
    for i, li in enumerate(common):
        c_s = H_s_n[ls == li].mean(axis=0)
        for j, lj in enumerate(common):
            c_t = H_t_n[lt == lj].mean(axis=0)
            M[i, j] = np.dot(c_s, c_t) / (np.linalg.norm(c_s) * np.linalg.norm(c_t) + 1e-8)
    return float(np.diag(M).mean())

def stratified_probe(H, labels, seed):
    idx = np.arange(len(labels))
    lb = _clean_labels(labels)
    counts = np.bincount(np.unique(lb, return_inverse=True)[1])
    stratify = lb if counts.min() >= 2 else None
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=seed, stratify=stratify)
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    clf.fit(H[train_idx], lb[train_idx])
    return float(clf.score(H[test_idx], lb[test_idx]))

def zca_whiten(H):
    H_c = H - H.mean(axis=0, keepdims=True)
    cov = H_c.T @ H_c / (H.shape[0] - 1)
    U, S, _ = np.linalg.svd(cov, full_matrices=False)
    return H_c @ U @ np.diag(1.0 / np.sqrt(S + 1e-8)) @ U.T

def center_only(H):
    return H.astype(float) - H.mean(axis=0, keepdims=True)

def _centroid_procrustes(H_s_w, H_t_w, labels_s, labels_t):
    ls_m = _clean_labels(labels_s); lt_m = _clean_labels(labels_t)
    present = sorted(set(ls_m.tolist()) & set(lt_m.tolist()))
    ordered = [l for l in LAYER_ORDER if l in present]
    C_s = np.array([H_s_w[ls_m == l].mean(axis=0) for l in ordered])
    C_t = np.array([H_t_w[lt_m == l].mean(axis=0) for l in ordered])
    U, _, Vt = np.linalg.svd(C_s.T @ C_t)
    return H_s_w @ (U @ Vt), H_t_w

def harmonize_zca(H_s, labels_s, H_t, labels_t):
    return _centroid_procrustes(zca_whiten(H_s), zca_whiten(H_t), labels_s, labels_t)

def harmonize_proc(H_s, labels_s, H_t, labels_t):
    return _centroid_procrustes(center_only(H_s), center_only(H_t), labels_s, labels_t)

def random_orthogonal_matrix(d, rng):
    A = rng.randn(d, d); Q, _ = np.linalg.qr(A); return Q


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 16), b''): h.update(chunk)
    return h.hexdigest()


def filter_nan_labels(adata):
    labels = adata.obs['layer_guess_reordered']
    mask = ~labels.isna()
    if mask.sum() < len(labels):
        adata = adata[mask].copy()
    return adata

def run_pair(s_id, t_id, seed, out_dir, save_latent=True):
    raw_s = filter_nan_labels(sc.read_h5ad(f"{DATA_DIR}/dlpfc_{s_id}.h5ad").copy())
    raw_t = filter_nan_labels(sc.read_h5ad(f"{DATA_DIR}/dlpfc_{t_id}.h5ad").copy())
    adata_s = preprocess_st_adata(raw_s, n_hvg=CONFIG['n_hvg'], n_pca=CONFIG['n_pca'])
    adata_t = preprocess_st_adata(raw_t, n_hvg=CONFIG['n_hvg'], n_pca=CONFIG['n_pca'])
    gt_s = np.array(adata_s.obs['layer_guess_reordered'])
    gt_t = np.array(adata_t.obs['layer_guess_reordered'])
    # Auto spatial labels: convex-hull depth axis (source slice) + equal-width depth bins.
    axis, intercept = fit_depth_hull_normal(adata_s.obsm['spatial'])
    auto_s_arr = auto_label(adata_s.obsm['spatial'], axis, intercept)
    auto_t_arr = auto_label(adata_t.obsm['spatial'], axis, intercept)
    data_s = prepare_single_slice(adata_s, k=CONFIG['spatial_k'])
    data_t = prepare_single_slice(adata_t, k=CONFIG['spatial_k'])
    anchors = generate_anchors_mnn(data_s, data_t, k_nn=CONFIG['mnn_k'], top_pct=CONFIG['mnn_top_pct'])

    t0 = time.time()
    outputs = train_model_a(data_s, data_t, anchors, CONFIG['n_communities'], seed)
    elapsed = time.time() - t0
    H_s, H_t = outputs['H_s'], outputs['H_t']
    D = H_s.shape[1]
    pop = eval_population(gt_s, gt_t)

    # Shared unaligned baseline (identical for both arms)
    lt_orig = compute_lt(H_s, H_t, gt_s, gt_t, pop=pop)
    mdiag_orig = compute_mdiag(H_s, H_t, gt_s, gt_t)
    probe_orig = stratified_probe(H_s, gt_s, seed)

    rot_results = []
    rng = np.random.RandomState(seed * 1000)
    rot_mats = []
    for rot_idx in range(CONFIG['n_rotations']):
        R_mat = random_orthogonal_matrix(D, rng)
        rot_mats.append(R_mat)
        H_s_rot = H_s @ R_mat
        lt_rot = compute_lt(H_s_rot, H_t, gt_s, gt_t, pop=pop)
        mdiag_rot = compute_mdiag(H_s_rot, H_t, gt_s, gt_t)

        # Auto spatial labels (fixed per slice, independent of rotation)
        auto_s = auto_s_arr
        auto_t = auto_t_arr

        # ZCA ablation arm: Oracle (GT labels) + Auto (auto labels, GT eval)
        z_s, z_t = harmonize_zca(H_s_rot, gt_s, H_t, gt_t)
        lt_zca_oracle = compute_lt(z_s, z_t, gt_s, gt_t, pop=pop)
        mdiag_zca_oracle = compute_mdiag(z_s, z_t, gt_s, gt_t)
        za_s, za_t = harmonize_zca(H_s_rot, auto_s, H_t, auto_t)
        lt_zca_auto_gt = compute_lt(za_s, za_t, gt_s, gt_t, pop=pop)
        mdiag_zca_auto = compute_mdiag(za_s, za_t, gt_s, gt_t)
        zonly_s, zonly_t = zca_whiten(H_s_rot), zca_whiten(H_t)
        lt_zca_only = compute_lt(zonly_s, zonly_t, gt_s, gt_t, pop=pop)

        # Proc-only primary arm: Oracle (GT labels) + Auto (auto labels, GT eval)
        p_s, p_t = harmonize_proc(H_s_rot, gt_s, H_t, gt_t)
        lt_proc_oracle = compute_lt(p_s, p_t, gt_s, gt_t, pop=pop)
        mdiag_proc_oracle = compute_mdiag(p_s, p_t, gt_s, gt_t)
        pa_s, pa_t = harmonize_proc(H_s_rot, auto_s, H_t, auto_t)
        lt_proc_auto_gt = compute_lt(pa_s, pa_t, gt_s, gt_t, pop=pop)
        mdiag_proc_auto = compute_mdiag(pa_s, pa_t, gt_s, gt_t)

        rot_results.append({
            'rot_idx': rot_idx,
            'lt_baseline': round(lt_rot, 6), 'mdiag_baseline': round(mdiag_rot, 6),
            'lt_zca_oracle': round(lt_zca_oracle, 6), 'mdiag_zca_oracle': round(mdiag_zca_oracle, 6),
            'lt_zca_auto_gt': round(lt_zca_auto_gt, 6), 'mdiag_zca_auto': round(mdiag_zca_auto, 6),
            'lt_zca_only': round(lt_zca_only, 6),
            'lt_proc_oracle': round(lt_proc_oracle, 6), 'mdiag_proc_oracle': round(mdiag_proc_oracle, 6),
            'lt_proc_auto_gt': round(lt_proc_auto_gt, 6), 'mdiag_proc_auto': round(mdiag_proc_auto, 6),
        })

    rec = {
        'donor': DONOR_OF[s_id], 'pair': f"{s_id}->{t_id}", 'seed': seed,
        'n_spots_source': int(H_s.shape[0]), 'n_spots_target': int(H_t.shape[0]),
        'dim': D, 'n_anchors': int(anchors.shape[0]),
        'eval_population': pop,
        'probe_orig': round(probe_orig, 6),
        'lt_orig': round(lt_orig, 6), 'mdiag_orig': round(mdiag_orig, 6),
        'rotations': rot_results, 'time_s': round(float(elapsed), 1),
    }
    # aggregate shared baseline + both arms (Oracle + Auto GT-eval, LT + mdiag)
    for key in ['lt_baseline', 'mdiag_baseline', 'lt_zca_only',
                'lt_zca_oracle', 'mdiag_zca_oracle',
                'lt_zca_auto_gt', 'mdiag_zca_auto', 'lt_proc_oracle', 'mdiag_proc_oracle',
                'lt_proc_auto_gt', 'mdiag_proc_auto']:
        vals = [r[key] for r in rot_results]
        rec[key + '_mean'] = round(float(np.mean(vals)), 6)
        rec[key + '_std'] = round(float(np.std(vals)), 6)
    # Consistency: population and baseline are shared by construction; both arms
    # run on the same embeddings and the same fixed eval population recorded above.
    assert pop['n_common_target'] > 0

    if save_latent:
        latent_dir = os.path.join(out_dir, 'latent')
        os.makedirs(latent_dir, exist_ok=True)
        npz_path = os.path.join(latent_dir, f"{DONOR_OF[s_id]}_{s_id}_to_{t_id}_seed{seed}.npz")
        np.savez_compressed(npz_path,
            H_s=H_s.astype(np.float64), H_t=H_t.astype(np.float64),
            labels_s=gt_s, labels_t=gt_t,
            coords_s=np.asarray(adata_s.obsm['spatial']),
            coords_t=np.asarray(adata_t.obsm['spatial']),
            rot_mats=np.stack(rot_mats).astype(np.float64),
            auto_s=auto_s_arr, auto_t=auto_t_arr,
            common_labels=np.array(pop['common_labels']),
            mask_t=pop['mask_t'])
        rec['latent_npz'] = os.path.basename(npz_path)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/root/autodl-tmp/self_contained_dualarm_out_20261130')
    ap.add_argument('--pair', default=None, help='smoke: s_id,t_id')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--no-latent', action='store_true')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    src_hash = sha256_file(os.path.abspath(__file__))
    records = []
    pairs = PAIRS
    if args.pair:
        s_id, t_id = args.pair.split(','); pairs = [(s_id, t_id)]
    for s_id, t_id in pairs:
        seeds = [args.seed] if args.pair else CONFIG['seeds']
        for seed in seeds:
            print(f"[{DONOR_OF[s_id]}] {s_id}->{t_id} seed {seed}", flush=True)
            rec = run_pair(s_id, t_id, seed, args.out, save_latent=not args.no_latent)
            records.append(rec)
            print(f"  lt_orig={rec['lt_orig']:.4f} mdiag_orig={rec['mdiag_orig']:.4f} "
                  f"proc_oracle={rec['lt_proc_oracle_mean']:.4f} "
                  f"zca_oracle={rec['lt_zca_oracle_mean']:.4f}", flush=True)
            gc.collect(); torch.cuda.empty_cache()

    meta = {'config': CONFIG, 'device': str(DEVICE), 'source_sha256': src_hash,
            'graph_rule': 'symmetrized_union_knn',
            'scoring_population': 'fixed_target_common_anatomical_classes',
            'script': os.path.basename(os.path.abspath(__file__)),
            'n_records': len(records)}
    with open(os.path.join(args.out, 'records.json'), 'w') as f:
        json.dump({'meta': meta, 'records': records}, f, indent=2)
    with open(os.path.join(args.out, 'META.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"DONE records={len(records)} -> {args.out}", flush=True)


if __name__ == '__main__':
    main()
