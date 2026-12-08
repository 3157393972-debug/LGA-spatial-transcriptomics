#!/usr/bin/env python3
"""Figure 6 centered-Procrustes rerun (Plan A).

Two alignment modes:
  center (default): Oracle/Auto first center source and target embeddings
      (subtract per-section column mean), then fit centroid SVD Procrustes;
      NO ZCA whitening. Before (original) and post-rotation LT stay on raw
      embeddings, unchanged.
  raw: legacy uncentered Procrustes (archived Fig6 protocol), retained only
      for smoke reconciliation against the previous raw batch.

Representations, fixed common-class target mask, rotations, seeds and
fit protocols are unchanged from figure6_rerun.py.

Env:
  MODE           center | raw (default center)
  PAIR           optional, e.g. 151673->151674, for one-pair smoke
  OUT_DIR        results dir
  OUT_JSON       output json name
"""
import sys, os, json, gc
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import scanpy as sc
from sklearn.decomposition import PCA
from sklearn.random_projection import GaussianRandomProjection
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from scipy.sparse import csr_matrix
import torch_geometric.nn as gnn
from torch_geometric.utils import from_scipy_sparse_matrix

from data import preprocess_st_adata, build_spatial_weighted_graph
from common import fixed_common_mask, lt_target_fixed

DATA_DIR = os.environ.get("DATA_DIR", "/root/autodl-tmp/j")
OUT_DIR = os.environ.get("OUT_DIR", "/root/autodl-tmp/rerun_20261202/results")
OUT_JSON = os.environ.get("OUT_JSON", "figure6_center_records.json")
MODE = os.environ.get("MODE", "center")
ONLY_PAIR = os.environ.get("PAIR", "")
SID = os.environ.get("SID", "")
TID = os.environ.get("TID", "")

PAIRS = [("151673", "151674"), ("151674", "151675"), ("151675", "151676")]
SEEDS = [42, 123, 456]
LAYER_ORDER = ["Layer_1", "Layer_2", "Layer_3", "Layer_4", "Layer_5", "Layer_6", "WM"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def linear_probe(X, y, seed=42):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    clf.fit(X_tr, y_tr)
    return clf.score(X_te, y_te)


def random_rotation(dim, rng):
    G = rng.randn(dim, dim)
    Q, _ = np.linalg.qr(G)
    return Q


# ---------- legacy raw harmonize (archived Fig6, reconciliation only) ----------
def lga_harmonize_raw(H_s, labels_s, H_t, labels_t):
    ordered = [l for l in LAYER_ORDER if l in set(labels_s) and set(labels_t)]
    C_s = np.array([H_s[np.array(labels_s) == l].mean(axis=0) for l in ordered])
    C_t = np.array([H_t[np.array(labels_t) == l].mean(axis=0) for l in ordered])
    U, _, Vt = np.linalg.svd(C_s.T @ C_t)
    return H_s @ (U @ Vt), H_t


def lga_auto_harmonize_raw(H_s, coords_s, H_t, coords_t, K=7):
    from scipy.spatial import ConvexHull
    def fit_depth(pts):
        hull = ConvexHull(pts)
        hp = pts[hull.vertices].astype(np.float64)
        best = max(((i, j) for i in range(len(hp)) for j in range(i + 1, len(hp))),
                   key=lambda p: np.linalg.norm(hp[p[0]] - hp[p[1]]))
        axis = hp[best[1]] - hp[best[0]]
        axis /= np.linalg.norm(axis)
        return (pts - hp[best[0]]) @ axis
    ds = fit_depth(coords_s); dt = fit_depth(coords_t)
    q = np.percentile(np.concatenate([ds, dt]), np.linspace(0, 100, K + 1))
    Cs, Ct = [], []
    for k in range(K):
        ms = (ds >= q[k]) & (ds < q[k + 1]) if k < K - 1 else (ds >= q[k])
        mt = (dt >= q[k]) & (dt < q[k + 1]) if k < K - 1 else (dt >= q[k])
        if ms.sum() > 0 and mt.sum() > 0:
            Cs.append(H_s[ms].mean(0)); Ct.append(H_t[mt].mean(0))
    Cs, Ct = np.array(Cs), np.array(Ct)
    U, _, Vt = np.linalg.svd(Cs.T @ Ct)
    return H_s @ (U @ Vt), H_t


# ---------- centered Procrustes (default Plan A; no ZCA) ----------
def _center(H):
    return H - H.mean(axis=0, keepdims=True)


def lga_harmonize_center(H_s, labels_s, H_t, labels_t):
    a = _center(H_s); b = _center(H_t)
    ordered = [l for l in LAYER_ORDER if l in set(labels_s) and set(labels_t)]
    C_s = np.array([a[np.array(labels_s) == l].mean(axis=0) for l in ordered])
    C_t = np.array([b[np.array(labels_t) == l].mean(axis=0) for l in ordered])
    U, _, Vt = np.linalg.svd(C_s.T @ C_t)
    return a @ (U @ Vt), b


def lga_auto_harmonize_center(H_s, coords_s, H_t, coords_t, K=7):
    from scipy.spatial import ConvexHull
    a = _center(H_s); b = _center(H_t)

    def fit_depth(pts):
        hull = ConvexHull(pts)
        hp = pts[hull.vertices].astype(np.float64)
        best = max(((i, j) for i in range(len(hp)) for j in range(i + 1, len(hp))),
                   key=lambda p: np.linalg.norm(hp[p[0]] - hp[p[1]]))
        axis = hp[best[1]] - hp[best[0]]
        axis /= np.linalg.norm(axis)
        return (pts - hp[best[0]]) @ axis
    ds = fit_depth(coords_s); dt = fit_depth(coords_t)
    q = np.percentile(np.concatenate([ds, dt]), np.linspace(0, 100, K + 1))
    Cs, Ct = [], []
    for k in range(K):
        ms = (ds >= q[k]) & (ds < q[k + 1]) if k < K - 1 else (ds >= q[k])
        mt = (dt >= q[k]) & (dt < q[k + 1]) if k < K - 1 else (dt >= q[k])
        if ms.sum() > 0 and mt.sum() > 0:
            Cs.append(a[ms].mean(0)); Ct.append(b[mt].mean(0))
    Cs, Ct = np.array(Cs), np.array(Ct)
    U, _, Vt = np.linalg.svd(Cs.T @ Ct)
    return a @ (U @ Vt), b


if MODE == "center":
    harmonize_oracle = lga_harmonize_center
    harmonize_auto = lga_auto_harmonize_center
else:
    harmonize_oracle = lga_harmonize_raw
    harmonize_auto = lga_auto_harmonize_raw


def score_arms(H_s, H_t, labels_s, labels_t, mask_t, coords_s, coords_t, n_rot, seed):
    """Before/rotated on raw embeddings; Oracle/Auto per MODE."""
    lt_orig, n_mask = lt_target_fixed(H_s, H_t, labels_s, labels_t, mask_t)
    rot, ora, auto = [], [], []
    rng = np.random.RandomState(seed * 1000 + n_rot)
    for _ in range(n_rot):
        R = random_rotation(H_s.shape[1], rng)
        Hs_r = H_s @ R
        rot.append(lt_target_fixed(Hs_r, H_t, labels_s, labels_t, mask_t)[0])
        Hs_o, Ht_w = harmonize_oracle(Hs_r, labels_s, H_t, labels_t)
        ora.append(lt_target_fixed(Hs_o, Ht_w, labels_s, labels_t, mask_t)[0])
        Hs_a, Ht_aw = harmonize_auto(Hs_r, coords_s, H_t, coords_t)
        auto.append(lt_target_fixed(Hs_a, Ht_aw, labels_s, labels_t, mask_t)[0])
    return {"lt_original": float(lt_orig), "n_mask": n_mask,
            "lt_post_rotation": float(np.mean(rot)),
            "lt_lga_oracle": float(np.mean(ora)),
            "lt_lga_auto": float(np.mean(auto)),
            "rot_lt": [float(x) for x in rot], "oracle_lt": [float(x) for x in ora],
            "auto_lt": [float(x) for x in auto]}


# ---------- representation models (unchanged from baseline) ----------
class GCNEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim=128, out_dim=32):
        super().__init__()
        self.conv1 = gnn.GCNConv(in_dim, hidden_dim)
        self.conv2 = gnn.GCNConv(hidden_dim, out_dim)
    def forward(self, x, ei, ew=None):
        return self.conv2(F.relu(self.conv1(x, ei, ew)), ei, ew)


class GCNDecoder(nn.Module):
    def __init__(self, in_dim, hidden_dim=128, out_dim=None):
        super().__init__()
        self.conv1 = gnn.GCNConv(in_dim, hidden_dim)
        self.conv2 = gnn.GCNConv(hidden_dim, out_dim)
    def forward(self, h, ei, ew=None):
        return self.conv2(F.relu(self.conv1(h, ei, ew)), ei, ew)


class GCNAutoencoder(nn.Module):
    def __init__(self, in_dim, hidden_dim=128, latent_dim=32):
        super().__init__()
        self.encoder = GCNEncoder(in_dim, hidden_dim, latent_dim)
        self.decoder = GCNDecoder(latent_dim, hidden_dim, in_dim)
    def forward(self, x, ei, ew=None):
        h = self.encoder(x, ei, ew)
        return self.decoder(h, ei, ew), h


def train_gcn_ae(X_in, ei, ew, n_epochs=200, lr=1e-3, latent_dim=32):
    X = X_in.astype(np.float32); X_t = torch.from_numpy(X).to(device)
    ei = ei.to(device); ew = ew.float().to(device) if ew is not None else None
    model = GCNAutoencoder(X.shape[1], hidden_dim=128, latent_dim=latent_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(n_epochs):
        opt.zero_grad()
        x_rec, _ = model(X_t, ei, ew)
        F.mse_loss(x_rec, X_t).backward(); opt.step()
    model.eval()
    with torch.no_grad():
        _, h = model(X_t, ei, ew)
    return h.cpu().numpy()


class VAE(nn.Module):
    def __init__(self, in_dim, hidden_dim=256, latent_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, in_dim))
    def encode(self, x):
        h = self.encoder(x); return self.mu(h), self.logvar(h)
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar); return mu + std * torch.randn_like(std)
    def forward(self, x):
        mu, logvar = self.encode(x); z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar
    def get_latent(self, x):
        mu, _ = self.encode(x); return mu


def train_vae(X_in, n_epochs=300, lr=1e-3, latent_dim=32):
    X = torch.from_numpy(X_in.astype(np.float32)).to(device)
    model = VAE(X.shape[1], hidden_dim=256, latent_dim=latent_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(n_epochs):
        opt.zero_grad()
        x_rec, mu, logvar = model(X)
        recon = F.mse_loss(x_rec, X, reduction="sum") / X.shape[0]
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / X.shape[0]
        (recon + 0.001 * kl).backward(); opt.step()
    model.eval()
    with torch.no_grad():
        h = model.get_latent(X)
    return h.cpu().numpy()


def main():
    all_results = {}
    if SID and TID:
        pairs = [(SID.strip(), TID.strip())]
    elif ONLY_PAIR:
        parts = ONLY_PAIR.replace(",", "->").split("->")
        pairs = [(parts[0].strip(), parts[1].strip())]
    else:
        pairs = PAIRS
    for sid_s, sid_t in pairs:
        pk = f"{sid_s}->{sid_t}"
        print(f"\n=== {pk} [{MODE}] ===", flush=True)
        a_s = sc.read_h5ad(f"{DATA_DIR}/dlpfc_{sid_s}.h5ad")
        a_t = sc.read_h5ad(f"{DATA_DIR}/dlpfc_{sid_t}.h5ad")
        a_s = preprocess_st_adata(a_s); a_t = preprocess_st_adata(a_t)
        labels_s = np.array(a_s.obs["layer_guess_reordered"].astype(str))
        labels_t = np.array(a_t.obs["layer_guess_reordered"].astype(str))
        coords_s = a_s.obsm["spatial"]; coords_t = a_t.obsm["spatial"]
        X_s_raw = a_s.X.toarray() if hasattr(a_s.X, "toarray") else a_s.X
        X_t_raw = a_t.X.toarray() if hasattr(a_t.X, "toarray") else a_t.X
        scaler = StandardScaler(); X_s = scaler.fit_transform(X_s_raw); X_t = scaler.transform(X_t_raw)
        mask_t, common = fixed_common_mask(labels_s, labels_t)
        n_target = int(len(labels_t))
        print(f"  S {X_s.shape} T {X_t.shape} mask {int(mask_t.sum())}/{n_target} common {list(common)}", flush=True)
        meta = {"pair": pk, "n_mask": int(mask_t.sum()), "n_target": n_target,
                "common": list(common), "alignment": MODE, "batch": "center_rerun_20261202"}

        # PCA
        pca = PCA(n_components=50, random_state=42)
        H_s = pca.fit_transform(X_s); H_t = pca.transform(X_t)
        rec = score_arms(H_s, H_t, labels_s, labels_t, mask_t, coords_s, coords_t, 10, 42)
        rec.update(meta); rec["method"] = "PCA"
        rec["probe"] = float(np.mean([linear_probe(H_s, labels_s, s) for s in SEEDS]))
        all_results[f"pca_{pk}"] = rec
        print(f"  PCA  orig {rec['lt_original']:.4f} rot {rec['lt_post_rotation']:.4f} O {rec['lt_lga_oracle']:.4f} A {rec['lt_lga_auto']:.4f}", flush=True)

        # Random Projection
        rp_orig, rp_rot, rp_ora, rp_auto, rp_probe, rp_per_seed = [], [], [], [], [], []
        for seed in SEEDS:
            rp = GaussianRandomProjection(n_components=32, random_state=seed)
            H_s = rp.fit_transform(X_s); H_t = rp.transform(X_t)
            rp_probe.append(linear_probe(H_s, labels_s, seed))
            r = score_arms(H_s, H_t, labels_s, labels_t, mask_t, coords_s, coords_t, 3, seed)
            rp_orig.append(r["lt_original"]); rp_rot.append(r["lt_post_rotation"])
            rp_ora.append(r["lt_lga_oracle"]); rp_auto.append(r["lt_lga_auto"])
            rp_per_seed.append(r)
        all_results[f"rp_{pk}"] = {"method": "Random Projection", **meta,
            "probe": float(np.mean(rp_probe)), "lt_original": float(np.mean(rp_orig)),
            "lt_post_rotation": float(np.mean(rp_rot)), "lt_lga_oracle": float(np.mean(rp_ora)),
            "lt_lga_auto": float(np.mean(rp_auto)), "per_seed": rp_per_seed}
        print(f"  RP    orig {np.mean(rp_orig):.4f} rot {np.mean(rp_rot):.4f} O {np.mean(rp_ora):.4f} A {np.mean(rp_auto):.4f}", flush=True)

        # GCN-AE gcn_v2
        expr_s = a_s.X.toarray() if hasattr(a_s.X, "toarray") else a_s.X
        expr_t = a_t.X.toarray() if hasattr(a_t.X, "toarray") else a_t.X
        A_s, _, _, _, _ = build_spatial_weighted_graph(coords_s, expr_s, k=10, use_spearman=True)
        A_t, _, _, _, _ = build_spatial_weighted_graph(coords_t, expr_t, k=10, use_spearman=True)
        ei_s, ew_s = from_scipy_sparse_matrix(csr_matrix(A_s))
        ei_t, ew_t = from_scipy_sparse_matrix(csr_matrix(A_t))
        g_orig, g_rot, g_ora, g_auto, g_probe, g_per_seed = [], [], [], [], [], []
        for seed in SEEDS:
            torch.manual_seed(seed); np.random.seed(seed)
            H_s = train_gcn_ae(X_s, ei_s, ew_s)
            H_t = train_gcn_ae(X_t, ei_t, ew_t)
            g_probe.append(linear_probe(H_s, labels_s, seed))
            r = score_arms(H_s, H_t, labels_s, labels_t, mask_t, coords_s, coords_t, 3, seed)
            g_orig.append(r["lt_original"]); g_rot.append(r["lt_post_rotation"])
            g_ora.append(r["lt_lga_oracle"]); g_auto.append(r["lt_lga_auto"])
            g_per_seed.append(r)
            gc.collect(); torch.cuda.empty_cache()
        all_results[f"gcn_ae_{pk}"] = {"method": "GCN-AE", **meta,
            "probe": float(np.mean(g_probe)), "lt_original": float(np.mean(g_orig)),
            "lt_post_rotation": float(np.mean(g_rot)), "lt_lga_oracle": float(np.mean(g_ora)),
            "lt_lga_auto": float(np.mean(g_auto)), "per_seed": g_per_seed}
        print(f"  GCN   orig {np.mean(g_orig):.4f} rot {np.mean(g_rot):.4f} O {np.mean(g_ora):.4f} A {np.mean(g_auto):.4f}", flush=True)

        # VAE
        vae_orig, vae_rot, vae_ora, vae_auto, vae_probe, vae_per_seed = [], [], [], [], [], []
        for seed in SEEDS:
            torch.manual_seed(seed); np.random.seed(seed)
            H_s = train_vae(X_s); H_t = train_vae(X_t)
            vae_probe.append(linear_probe(H_s, labels_s, seed))
            r = score_arms(H_s, H_t, labels_s, labels_t, mask_t, coords_s, coords_t, 3, seed)
            vae_orig.append(r["lt_original"]); vae_rot.append(r["lt_post_rotation"])
            vae_ora.append(r["lt_lga_oracle"]); vae_auto.append(r["lt_lga_auto"])
            vae_per_seed.append(r)
            gc.collect(); torch.cuda.empty_cache()
        all_results[f"vae_{pk}"] = {"method": "VAE", **meta,
            "probe": float(np.mean(vae_probe)), "lt_original": float(np.mean(vae_orig)),
            "lt_post_rotation": float(np.mean(vae_rot)), "lt_lga_oracle": float(np.mean(vae_ora)),
            "lt_lga_auto": float(np.mean(vae_auto)), "per_seed": vae_per_seed}
        print(f"  VAE   orig {np.mean(vae_orig):.4f} rot {np.mean(vae_rot):.4f} O {np.mean(vae_ora):.4f} A {np.mean(vae_auto):.4f}", flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, OUT_JSON), "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {len(all_results)} records to {OUT_DIR}/{OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
