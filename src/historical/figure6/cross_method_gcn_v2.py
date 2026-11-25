
import sys, os, json, gc
sys.path.insert(0, '/root/autodl-tmp/j')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as gnn
from torch_geometric.utils import from_scipy_sparse_matrix
from scipy.sparse import csr_matrix
import scanpy as sc
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from data import preprocess_st_adata, build_spatial_weighted_graph

print('PROPER GCN AUTOENCODER LGA VALIDATION')
print('=' * 70)

pairs = [('151673', '151674'), ('151674', '151675'), ('151675', '151676')]
SEEDS = [42, 123, 456]
LAYER_ORDER = ['Layer_1', 'Layer_2', 'Layer_3', 'Layer_4', 'Layer_5', 'Layer_6', 'WM']

def whiten(X, reg=1e-5):
    X_c = X - X.mean(axis=0, keepdims=True)
    cov = (X_c.T @ X_c) / (X.shape[0] - 1)
    cov += reg * np.eye(cov.shape[0])
    U, s, _ = np.linalg.svd(cov)
    return X_c @ U @ np.diag(1.0 / np.sqrt(s)) @ U.T

def linear_probe(X, y, seed=42):
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    clf = LogisticRegression(max_iter=2000, multi_class='multinomial', random_state=seed)
    clf.fit(X_train, y_train)
    return clf.score(X_test, y_test)

def compute_lt(X_s, X_t, labels_s, labels_t):
    X_s_n = X_s / (np.linalg.norm(X_s, axis=1, keepdims=True) + 1e-8)
    X_t_n = X_t / (np.linalg.norm(X_t, axis=1, keepdims=True) + 1e-8)
    sim = X_s_n @ X_t_n.T
    matches = np.argmax(sim, axis=1)
    return np.mean([1.0 if labels_s[i] == labels_t[matches[i]] else 0.0 for i in range(len(labels_s))])

def random_rotation(dim):
    G = np.random.randn(dim, dim)
    Q, _ = np.linalg.qr(G)
    return Q

def lga_harmonize(H_s, labels_s, H_t, labels_t):
    ordered = [l for l in LAYER_ORDER if l in set(labels_s) and l in set(labels_t)]
    C_s = np.array([H_s[np.array(labels_s) == l].mean(axis=0) for l in ordered])
    C_t = np.array([H_t[np.array(labels_t) == l].mean(axis=0) for l in ordered])
    U, _, Vt = np.linalg.svd(C_s.T @ C_t)
    return H_s @ (U @ Vt), H_t

def lga_auto_harmonize(H_s, coords_s, H_t, coords_t, K=7):
    from scipy.spatial import ConvexHull
    def fit_depth(pts):
        hull = ConvexHull(pts)
        hp = pts[hull.vertices].astype(np.float64)
        best = max(((i,j) for i in range(len(hp)) for j in range(i+1,len(hp))), key=lambda p: np.linalg.norm(hp[p[0]]-hp[p[1]]))
        axis = hp[best[1]] - hp[best[0]]
        axis /= np.linalg.norm(axis)
        return (pts - hp[best[0]]) @ axis
    ds = fit_depth(coords_s)
    dt = fit_depth(coords_t)
    q = np.percentile(np.concatenate([ds, dt]), np.linspace(0, 100, K+1))
    Cs, Ct = [], []
    for k in range(K):
        ms = (ds >= q[k]) & (ds < q[k+1]) if k < K-1 else (ds >= q[k])
        mt = (dt >= q[k]) & (dt < q[k+1]) if k < K-1 else (dt >= q[k])
        if ms.sum() > 0 and mt.sum() > 0:
            Cs.append(H_s[ms].mean(0)); Ct.append(H_t[mt].mean(0))
    Cs, Ct = np.array(Cs), np.array(Ct)
    U, _, Vt = np.linalg.svd(Cs.T @ Ct)
    return H_s @ (U @ Vt), H_t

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

def train_gcn_ae(X_in, ei, ew, n_epochs=200, lr=1e-3, latent_dim=32, device='cpu'):
    X = X_in.astype(np.float32); X_t = torch.from_numpy(X).to(device)
    ei = ei.to(device); ew = ew.float().to(device) if ew is not None else None
    model = GCNAutoencoder(X.shape[1], hidden_dim=128, latent_dim=latent_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(n_epochs):
        opt.zero_grad()
        x_rec, _ = model(X_t, ei, ew)
        F.mse_loss(x_rec, X_t).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        _, h = model(X_t, ei, ew)
    return h.cpu().numpy()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')
all_results = {}

for sid_s, sid_t in pairs:
    pk = f'{sid_s}->{sid_t}'
    print(f'\n=== {pk} ===')
    adata_s = sc.read_h5ad(f'/root/autodl-tmp/j/dlpfc_{sid_s}.h5ad')
    adata_t = sc.read_h5ad(f'/root/autodl-tmp/j/dlpfc_{sid_t}.h5ad')
    adata_s = preprocess_st_adata(adata_s)
    adata_t = preprocess_st_adata(adata_t)
    labels_s = np.array(adata_s.obs['layer_guess_reordered'].values.astype(str))
    labels_t = np.array(adata_t.obs['layer_guess_reordered'].values.astype(str))
    coords_s = adata_s.obsm['spatial']; coords_t = adata_t.obsm['spatial']
    X_s_raw = adata_s.X.toarray() if hasattr(adata_s.X, 'toarray') else adata_s.X
    X_t_raw = adata_t.X.toarray() if hasattr(adata_t.X, 'toarray') else adata_t.X
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_s_raw)
    X_t = scaler.transform(X_t_raw)
    print(f'  S: {X_s.shape}, T: {X_t.shape}')

    print('  Building spatial graphs...')
    expr_s = adata_s.X.toarray() if hasattr(adata_s.X, 'toarray') else adata_s.X
    expr_t = adata_t.X.toarray() if hasattr(adata_t.X, 'toarray') else adata_t.X
    A_s, _, _, _, _ = build_spatial_weighted_graph(coords_s, expr_s, k=10, use_spearman=True)
    A_t, _, _, _, _ = build_spatial_weighted_graph(coords_t, expr_t, k=10, use_spearman=True)
    ei_s, ew_s = from_scipy_sparse_matrix(csr_matrix(A_s))
    ei_t, ew_t = from_scipy_sparse_matrix(csr_matrix(A_t))
    print(f'  Edges: S={ei_s.shape[1]}, T={ei_t.shape[1]}')

    print('  --- GCN Autoencoder (32d, torch_geometric GCNConv) ---')
    gcn_probe, gcn_lt_orig, gcn_lt_rot, gcn_lt_oracle, gcn_lt_auto = [], [], [], [], []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        print(f'    Seed {seed}...')
        H_s = train_gcn_ae(X_s, ei_s, ew_s, n_epochs=200, lr=1e-3, latent_dim=32, device=device)
        H_t_gcn = train_gcn_ae(X_t, ei_t, ew_t, n_epochs=200, lr=1e-3, latent_dim=32, device=device)
        gcn_probe.append(linear_probe(H_s, labels_s, seed=seed))
        gcn_lt_orig.append(compute_lt(H_s, H_t_gcn, labels_s, labels_t))
        for _ in range(3):
            R = random_rotation(32)
            Hs_r = H_s @ R
            gcn_lt_rot.append(compute_lt(Hs_r, H_t_gcn, labels_s, labels_t))
            Hs_o, Ht_w = lga_harmonize(Hs_r, labels_s, H_t_gcn, labels_t)
            gcn_lt_oracle.append(compute_lt(Hs_o, Ht_w, labels_s, labels_t))
            Hs_a, Ht_aw = lga_auto_harmonize(Hs_r, coords_s, H_t_gcn, coords_t)
            gcn_lt_auto.append(compute_lt(Hs_a, Ht_aw, labels_s, labels_t))
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    
    all_results[pk] = {
        'method': 'GCN-AE (torch_geometric)', 'pair': pk,
        'probe': float(np.mean(gcn_probe)),
        'lt_original': float(np.mean(gcn_lt_orig)),
        'lt_post_rotation': float(np.mean(gcn_lt_rot)),
        'lt_lga_oracle': float(np.mean(gcn_lt_oracle)),
        'lt_lga_auto': float(np.mean(gcn_lt_auto)),
    }
    m = np.mean; print(f'    Probe={m(gcn_probe):.4f} LT_orig={m(gcn_lt_orig):.4f} LT_rot={m(gcn_lt_rot):.4f} LGA-Oracle={m(gcn_lt_oracle):.4f} LGA-Auto={m(gcn_lt_auto):.4f}')

with open('/root/autodl-tmp/cross_method_gcn_results.json', 'w') as f:
    json.dump(all_results, f, indent=2)
print(f'\nSaved.')

print('\n' + '=' * 80)
print('SUMMARY: Proper GCN Autoencoder LGA (Donor 3)')
print('=' * 80)
for k in sorted(all_results.keys()):
    r = all_results[k]
    print(f'{r["pair"]:<15} Probe={r["probe"]:.4f} LT_orig={r["lt_original"]:.4f} LT_rot={r["lt_post_rotation"]:.4f} LGA-Oracle={r["lt_lga_oracle"]:.4f} LGA-Auto={r["lt_lga_auto"]:.4f}')
print('Done.')
