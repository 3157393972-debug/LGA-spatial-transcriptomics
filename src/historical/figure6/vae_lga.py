'''VAE Autoencoder LGA: Cross-method validation with VAE representations'''
import sys, json, gc
sys.path.insert(0, '/root/autodl-tmp/j')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import scanpy as sc
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from scipy.spatial import ConvexHull

print('VAE AUTOENCODER LGA VALIDATION')
print('=' * 70)

pairs = [('151673', '151674'), ('151674', '151675'), ('151675', '151676')]
SEEDS = [42, 123, 456]
LAYER_ORDER = ['Layer_1', 'Layer_2', 'Layer_3', 'Layer_4', 'Layer_5', 'Layer_6', 'WM']

class VAE(nn.Module):
    def __init__(self, in_dim, hidden_dim=256, latent_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, in_dim),
        )
    
    def encode(self, x):
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar
    
    def get_latent(self, x):
        mu, _ = self.encode(x)
        return mu

def train_vae(X_in, n_epochs=300, lr=1e-3, latent_dim=32, device='cpu'):
    X = torch.from_numpy(X_in.astype(np.float32)).to(device)
    model = VAE(X.shape[1], hidden_dim=256, latent_dim=latent_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for epoch in range(n_epochs):
        opt.zero_grad()
        x_rec, mu, logvar = model(X)
        recon_loss = F.mse_loss(x_rec, X, reduction='sum') / X.shape[0]
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / X.shape[0]
        loss = recon_loss + 0.001 * kl_loss
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        h = model.get_latent(X)
    return h.cpu().numpy()

def whiten(X, reg=1e-5):
    X_c = X - X.mean(axis=0, keepdims=True)
    cov = (X_c.T @ X_c) / (X.shape[0] - 1)
    cov += reg * np.eye(cov.shape[0])
    U, s, _ = np.linalg.svd(cov)
    return X_c @ U @ np.diag(1.0 / np.sqrt(s)) @ U.T

def linear_probe(X, y, seed=42):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    clf = LogisticRegression(max_iter=2000, multi_class='multinomial', random_state=seed)
    clf.fit(X_tr, y_tr)
    return clf.score(X_te, y_te)

def compute_lt(X_s, X_t, labels_s, labels_t):
    X_sn = X_s / (np.linalg.norm(X_s, axis=1, keepdims=True) + 1e-8)
    X_tn = X_t / (np.linalg.norm(X_t, axis=1, keepdims=True) + 1e-8)
    sim = X_sn @ X_tn.T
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

def fit_depth(pts):
    hull = ConvexHull(pts)
    hp = pts[hull.vertices].astype(np.float64)
    best = max(((i,j) for i in range(len(hp)) for j in range(i+1,len(hp))),
               key=lambda p: np.linalg.norm(hp[p[0]]-hp[p[1]]))
    axis = hp[best[1]] - hp[best[0]]
    axis /= np.linalg.norm(axis)
    return (pts - hp[best[0]]) @ axis

def lga_auto_harmonize(H_s, coords_s, H_t, coords_t, K=7):
    ds = fit_depth(coords_s); dt = fit_depth(coords_t)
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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')
all_results = {}

for sid_s, sid_t in pairs:
    pk = f'{sid_s}->{sid_t}'
    print(f'\n=== {pk} ===')
    adata_s = sc.read_h5ad(f'/root/autodl-tmp/j/dlpfc_{sid_s}.h5ad')
    adata_t = sc.read_h5ad(f'/root/autodl-tmp/j/dlpfc_{sid_t}.h5ad')
    labels_s = np.array(adata_s.obs['layer_guess_reordered'].values.astype(str))
    labels_t = np.array(adata_t.obs['layer_guess_reordered'].values.astype(str))
    coords_s = adata_s.obsm['spatial']; coords_t = adata_t.obsm['spatial']
    
    X_s_raw = adata_s.X.toarray() if hasattr(adata_s.X, 'toarray') else adata_s.X
    X_t_raw = adata_t.X.toarray() if hasattr(adata_t.X, 'toarray') else adata_t.X
    
    # PCA to 50 for input
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_s_raw)
    X_t = scaler.transform(X_t_raw)
    from sklearn.decomposition import PCA
    pca = PCA(n_components=50, random_state=42)
    X_s = pca.fit_transform(X_s)
    X_t = pca.transform(X_t)
    
    print(f'  S: {X_s.shape}, T: {X_t.shape}')
    
    vae_probe, vae_lt_orig, vae_lt_rot, vae_lt_oracle, vae_lt_auto = [], [], [], [], []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        print(f'    Seed {seed}...')
        H_s = train_vae(X_s, n_epochs=300, lr=1e-3, latent_dim=32, device=device)
        H_t_vae = train_vae(X_t, n_epochs=300, lr=1e-3, latent_dim=32, device=device)
        vae_probe.append(linear_probe(H_s, labels_s, seed=seed))
        vae_lt_orig.append(compute_lt(H_s, H_t_vae, labels_s, labels_t))
        for _ in range(3):
            R = random_rotation(32)
            Hs_r = H_s @ R
            vae_lt_rot.append(compute_lt(Hs_r, H_t_vae, labels_s, labels_t))
            Hs_o, Ht_w = lga_harmonize(Hs_r, labels_s, H_t_vae, labels_t)
            vae_lt_oracle.append(compute_lt(Hs_o, Ht_w, labels_s, labels_t))
            Hs_a, Ht_aw = lga_auto_harmonize(Hs_r, coords_s, H_t_vae, coords_t)
            vae_lt_auto.append(compute_lt(Hs_a, Ht_aw, labels_s, labels_t))
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    
    all_results[pk] = {
        'method': 'VAE',
        'probe': float(np.mean(vae_probe)),
        'lt_original': float(np.mean(vae_lt_orig)),
        'lt_post_rotation': float(np.mean(vae_lt_rot)),
        'lt_lga_oracle': float(np.mean(vae_lt_oracle)),
        'lt_lga_auto': float(np.mean(vae_lt_auto)),
    }
    m = np.mean
    print(f'    Probe={m(vae_probe):.4f} LT_orig={m(vae_lt_orig):.4f} LT_rot={m(vae_lt_rot):.4f} LGA-Oracle={m(vae_lt_oracle):.4f} LGA-Auto={m(vae_lt_auto):.4f}')

with open('/root/autodl-tmp/vae_lga_results.json', 'w') as f:
    json.dump(all_results, f, indent=2)

print(f'\n{"="*80}')
print('SUMMARY: VAE Autoencoder LGA (Donor 3)')
print(f'{"="*80}')
for k in sorted(all_results.keys()):
    r = all_results[k]
    print(f'{r["probe"]:.4f}  {r["lt_original"]:.4f}  {r["lt_post_rotation"]:.4f}  {r["lt_lga_oracle"]:.4f}  {r["lt_lga_auto"]:.4f}')
print('Done.')
