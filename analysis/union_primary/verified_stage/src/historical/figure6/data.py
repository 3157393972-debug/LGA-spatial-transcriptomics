# CHNA-ST v0.1 数据加载与空间加权图构建（文献修正版 v2）
# 修复记录:
#   v2: 修复 HVG seurat_v3 与 log1p 冲突 → 改用 seurat + 在 HVG 前不做 log1p
#   v2: 修复 F import 位置 → 移到文件顶部
#   v2: 新增 compute_ncut_efficient 函数 → 解决 Ncut 内存爆炸问题

import numpy as np
import scanpy as sc
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
from sklearn.neighbors import kneighbors_graph
import torch
import torch.nn.functional as F
import warnings
warnings.filterwarnings('ignore')


def preprocess_st_adata(adata, n_hvg=2000, n_pca=50):
    """
    标准 ST 预处理管线。

    注意: HVG 筛选在 log-normalize 之前执行（seurat flavor 需要 counts），
    之后再做 log1p + scale + PCA。
    """
    # 1. 基本过滤
    sc.pp.filter_genes(adata, min_cells=10)
    sc.pp.filter_cells(adata, min_genes=100)

    # 2. HVG 筛选（在归一化之前，seurat 需要原始 counts）
    if adata.n_vars > n_hvg:
        sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg, flavor='seurat_v3')
        adata = adata[:, adata.var.highly_variable].copy()

    # 3. 归一化 + log
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # 4. Scale + PCA
    sc.pp.scale(adata)
    sc.tl.pca(adata, n_comps=n_pca)

    return adata


def compute_norm_adj(A):
    """
    对称归一化邻接矩阵: A_norm = D^{-1/2} (A + I) D^{-1/2}
    用于 GCN 前向传播 (CHNA-1)。
    """
    N = A.shape[0]
    A_tilde = A + np.eye(N)
    degrees = np.array(A_tilde.sum(axis=1)).flatten()
    d_inv_sqrt = np.where(degrees > 0, 1.0 / np.sqrt(degrees), 0.0)
    D_inv_sqrt = np.diag(d_inv_sqrt)
    return D_inv_sqrt @ A_tilde @ D_inv_sqrt


def build_spatial_weighted_graph(coords, expression, k=10, sigma_s=None,
                                  use_spearman=True):
    """构建空间加权混合图: A_ij = w_spatial * w_expr"""
    N = coords.shape[0]

    adj_knn = kneighbors_graph(coords, k, mode='distance', include_self=False)
    dist_matrix = adj_knn.toarray()

    if sigma_s is None:
        nonzero_dists = dist_matrix[dist_matrix > 0]
        sigma_s = np.median(nonzero_dists) if len(nonzero_dists) > 0 else 1.0
    spatial_weight = np.exp(-dist_matrix**2 / (2 * sigma_s**2))
    spatial_weight[dist_matrix == 0] = 0

    # Evaluate each unordered union-kNN pair once; retain either direction.
    rows, cols = np.nonzero(np.triu((dist_matrix > 0) | (dist_matrix.T > 0), k=1))
    expr_sim = np.zeros((N, N))
    for i, j in zip(rows, cols):
        if i < j:
            if use_spearman:
                try:
                    corr, _ = spearmanr(expression[i], expression[j])
                except:
                    corr = 0.0
            else:
                corr = np.corrcoef(expression[i], expression[j])[0, 1]
            corr = np.clip(corr, -1.0, 1.0)
            if np.isnan(corr):
                corr = 0.0
            expr_sim[i, j] = expr_sim[j, i] = 0.5 * (1 + corr)

    A = spatial_weight * expr_sim
    A = np.maximum(A, 0)
    A = 0.5 * (A + A.T)

    degrees = np.sum(A, axis=1)
    total_edge_weight = 0.5 * np.sum(degrees)
    n_components, _ = connected_components(csgraph=csr_matrix(A), directed=False)

    stats = {
        'sigma_s': sigma_s, 'k': k, 'n_nodes': N,
        'n_edges': np.count_nonzero(A) // 2,
        'total_edge_weight': total_edge_weight,
        'n_components': n_components,
        'mean_degree': np.mean(degrees),
        'median_degree': np.median(degrees),
    }

    return A, degrees, total_edge_weight, n_components, stats


def prepare_single_slice(adata, k=10, use_spearman=True):
    """准备单切片实验数据"""
    coords = adata.obsm['spatial']
    expression = adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X

    if 'X_pca' in adata.obsm:
        X = adata.obsm['X_pca'].astype(np.float32)
    else:
        X = expression.astype(np.float32)

    A, degrees, total_edge_weight, n_components, stats = \
        build_spatial_weighted_graph(coords, expression, k=k, use_spearman=use_spearman)

    A_norm = compute_norm_adj(A)
    B = A - np.outer(degrees, degrees) / (2 * total_edge_weight + 1e-12)

    data = {
        'X': torch.tensor(X, dtype=torch.float32),
        'A': A,
        'A_tensor': torch.tensor(A, dtype=torch.float32),
        'A_norm': torch.tensor(A_norm, dtype=torch.float32),
        'B': torch.tensor(B, dtype=torch.float32),
        'degrees': torch.tensor(degrees, dtype=torch.float32),
        'total_edge_weight': float(total_edge_weight),
        'coords': coords,
        'N': X.shape[0],
        'num_edges': stats['n_edges'],
        'n_components': int(n_components),
        'n_features': X.shape[1],
        'stats': stats,
    }

    if 'ground_truth' in adata.obs:
        data['ground_truth'] = adata.obs['ground_truth'].values

    return data


def prepare_slice_pair(adata_s, adata_t, k=10, use_spearman=True):
    """准备双切片对齐实验数据"""
    return (prepare_single_slice(adata_s, k=k, use_spearman=use_spearman),
            prepare_single_slice(adata_t, k=k, use_spearman=use_spearman))


def generate_anchors_expression(data_s, data_t, topk_pct=0.05):
    """基于PCA余弦相似度生成锚点对，返回 (M, 2) torch.LongTensor"""
    X_s = F.normalize(data_s['X'], p=2, dim=1)
    X_t = F.normalize(data_t['X'], p=2, dim=1)
    cos_sim = X_s @ X_t.T

    N_s, N_t = cos_sim.shape
    n_anchors = max(50, int(N_s * topk_pct))

    top_vals, top_idx = torch.topk(cos_sim, k=3, dim=1)

    anchor_dict = {}
    for i in range(N_s):
        for j_idx in range(3):
            j = top_idx[i, j_idx].item()
            sim = top_vals[i, j_idx].item()
            if j not in anchor_dict or sim > anchor_dict[j][1]:
                anchor_dict[j] = (i, sim)

    anchor_list = [(i, j) for j, (i, _) in anchor_dict.items()]
    if len(anchor_list) > n_anchors * 3:
        anchor_list.sort(key=lambda x: cos_sim[x[0], x[1]].item(), reverse=True)
        anchor_list = anchor_list[:n_anchors * 3]

    print(f"  生成 {len(anchor_list)} 个表达锚点对")
    return torch.tensor(anchor_list, dtype=torch.long)


def generate_anchors_mixed(data_s, data_t, topk_pct=0.05):
    """混合锚点策略 (v0.1: 仅表达相似性)"""
    return generate_anchors_expression(data_s, data_t, topk_pct=topk_pct)


def compute_ncut_efficient(R, A_sparse, degrees):
    """
    高效可微 Ncut 损失（避免 O(N²) 内存）。

    使用稀疏矩阵和恒等式加速:
    Σ_{i,j} A_ij (r_i - r_j)² = 2 · (r^T D r - r^T A r)
    其中 D = diag(degrees), r^T D r = Σ_i d_i · r_i²

    复杂度: O(|E|·K)，内存: O(|E| + N·K)
    """
    N, K = R.shape
    device = R.device
    loss = torch.tensor(0.0, device=device)

    # 预计算: r_k² 加权度
    for k in range(K):
        r_k = R[:, k]  # (N,)

        # r^T D r = Σ_i d_i · r_i²
        rDr = (degrees * r_k * r_k).sum()

        # r^T A r = Σ_{i,j} A_ij · r_i · r_j
        # 对于稀疏 A: Σ_{(i,j)∈E} A_ij · r_i · r_j
        # 使用稀疏矩阵乘法: (A @ r_k) · r_k / 2 (因为每条边算了两次)
        Ar = A_sparse @ r_k
        rAr = (Ar * r_k).sum()

        # cut_k = 2 · (rDr - rAr)
        cut_k = 2.0 * (rDr - rAr)

        # vol_k = Σ_i d_i · r_ik
        vol_k = (degrees * r_k).sum() + 1e-8

        loss = loss + cut_k / vol_k

    return loss


# --- DLPFC 数据加载 ---

def load_dlpfc(sample_id='151673', data_dir='./data'):
    """加载 DLPFC 数据（统一入口，支持 h5ad 和 CSV）"""
    import os
    import pandas as pd

    # 优先尝试 h5ad 格式
    h5ad_path = os.path.join(data_dir, f'dlpfc_{sample_id}.h5ad')
    if os.path.exists(h5ad_path):
        adata = sc.read(h5ad_path)
        print(f"  从 h5ad 加载 DLPFC {sample_id}: {adata.shape[0]} spots, {adata.shape[1]} genes")
        return adata

    # 回退到 CSV 缓存格式
    cache_dir = os.path.join(data_dir, 'dlpfc_cache')
    expr_path = os.path.join(cache_dir, f'dlpfc_{sample_id}_expr.csv')
    coord_path = os.path.join(cache_dir, f'dlpfc_{sample_id}_coord.csv')
    label_path = os.path.join(cache_dir, f'dlpfc_{sample_id}_label.csv')

    if os.path.exists(expr_path) and os.path.exists(coord_path):
        expr = pd.read_csv(expr_path, index_col=0)
        coords = pd.read_csv(coord_path, index_col=0)

        adata = sc.AnnData(expr.values)
        adata.obs_names = expr.index.values
        adata.var_names = expr.columns.values
        adata.obsm['spatial'] = coords.values

        if os.path.exists(label_path):
            labels = pd.read_csv(label_path, index_col=0)
            adata.obs['layer_guess_reordered'] = labels.values.flatten()

        print(f"  从缓存加载 DLPFC {sample_id}: {adata.shape[0]} spots, {adata.shape[1]} genes")
        return adata

    raise FileNotFoundError(
        f"DLPFC {sample_id} 缓存数据不存在。\n"
        f"请先运行 R 脚本从 spatialLIBD 导出数据到 {cache_dir}/。\n"
        f"参考: https://github.com/LieberInstitute/spatialLIBD"
    )


if __name__ == '__main__':
    print("CHNA-ST v0.1 数据模块加载成功")
    print("使用: from data import load_dlpfc, prepare_single_slice, prepare_slice_pair")

# --- 改进锚点生成 (v2) ---

def generate_anchors_mnn(data_s, data_t, topk_pct=0.05, k_nn=10):
    """
    MNN (Mutual Nearest Neighbors) 锚点生成。
    要求双向匹配：spot i in S 和 spot j in T 互为对方的 k-NN。
    返回 (M, 2) torch.LongTensor。
    """
    X_s = F.normalize(data_s['X'], p=2, dim=1)
    X_t = F.normalize(data_t['X'], p=2, dim=1)
    cos_sim = X_s @ X_t.T  # (N_s, N_t)

    N_s, N_t = cos_sim.shape
    n_anchors = max(50, int(N_s * topk_pct))

    # S -> T: 每个 source spot 的 top-k
    _, top_idx_st = torch.topk(cos_sim, k=k_nn, dim=1)  # (N_s, k)

    # T -> S: 每个 target spot 的 top-k
    _, top_idx_ts = torch.topk(cos_sim.t(), k=k_nn, dim=1)  # (N_t, k)

    # 构建 MNN 集合
    mnn_pairs = []
    for i in range(N_s):
        for j_idx in range(k_nn):
            j = top_idx_st[i, j_idx].item()
            # 检查 j 的 k-NN 中是否包含 i
            if i in top_idx_ts[j].tolist():
                sim = cos_sim[i, j].item()
                mnn_pairs.append((i, j, sim))

    if len(mnn_pairs) == 0:
        print(f"  MNN: 无互最近邻，回退到原始方法")
        return generate_anchors_expression(data_s, data_t, topk_pct=topk_pct)

    # 按相似度排序，取 top
    mnn_pairs.sort(key=lambda x: x[2], reverse=True)
    mnn_pairs = mnn_pairs[:n_anchors * 3]

    print(f"  MNN: {len(mnn_pairs)} 个锚点对 (从全量 {N_s*N_t} 对中筛选)")
    return torch.tensor([(i, j) for i, j, _ in mnn_pairs], dtype=torch.long)


def generate_anchors_mnn_spatial(data_s, data_t, topk_pct=0.05, k_nn=10,
                                  spatial_k=5, spatial_threshold=0.3):
    """
    MNN + 空间邻域一致性过滤。
    在 MNN 基础上，计算每个锚点对的空间邻域一致性，
    过滤掉空间上不一致的锚点。

    空间一致性：对于锚点对 (i, j)，检查 i 的空间邻居在 T 中的匹配
    是否也是 j 的空间邻居。
    """
    # 先获取 MNN 锚点
    X_s = F.normalize(data_s['X'], p=2, dim=1)
    X_t = F.normalize(data_t['X'], p=2, dim=1)
    cos_sim = X_s @ X_t.T

    N_s, N_t = cos_sim.shape
    n_anchors = max(50, int(N_s * topk_pct))

    _, top_idx_st = torch.topk(cos_sim, k=k_nn, dim=1)
    _, top_idx_ts = torch.topk(cos_sim.t(), k=k_nn, dim=1)

    # 构建 MNN 集合
    mnn_pairs = []
    mnn_set = set()  # (i, j) for fast lookup
    for i in range(N_s):
        for j_idx in range(k_nn):
            j = top_idx_st[i, j_idx].item()
            if i in top_idx_ts[j].tolist():
                sim = cos_sim[i, j].item()
                mnn_pairs.append((i, j, sim))
                mnn_set.add((i, j))

    if len(mnn_pairs) == 0:
        return generate_anchors_expression(data_s, data_t, topk_pct=topk_pct)

    # 空间邻域一致性评分
    coords_s = torch.tensor(data_s.get('coords', None))
    coords_t = torch.tensor(data_t.get('coords', None))

    if coords_s is None or coords_t is None:
        print(f"  MNN+Spatial: 无空间坐标，退化为纯 MNN")
        mnn_pairs.sort(key=lambda x: x[2], reverse=True)
        mnn_pairs = mnn_pairs[:n_anchors * 3]
        return torch.tensor([(i, j) for i, j, _ in mnn_pairs], dtype=torch.long)

    # 为每个 spot 预计算空间邻居
    def spatial_neighbors(coords, k):
        dist = torch.cdist(coords, coords)
        _, nn = torch.topk(dist, k=k+1, dim=1, largest=False)  # +1 因为包含自己
        return nn[:, 1:]  # 去掉自己

    nn_s = spatial_neighbors(coords_s, spatial_k)  # (N_s, spatial_k)
    nn_t = spatial_neighbors(coords_t, spatial_k)  # (N_t, spatial_k)

    # 为每个 spot 找到它在另一个切片中的最佳匹配 (用于空间一致性)
    best_match = torch.argmax(cos_sim, dim=1)  # (N_s,) -> T

    scored_pairs = []
    for i, j, sim in mnn_pairs:
        # i 的空间邻居
        neighbors_i = nn_s[i].tolist()
        # j 的空间邻居
        neighbors_j = nn_t[j].tolist()

        # 检查 i 的空间邻居在 T 中的匹配是否也是 j 的空间邻居
        spatial_score = 0.0
        for ni in neighbors_i:
            bm = best_match[ni].item()
            if bm in neighbors_j:
                spatial_score += 1.0 / spatial_k

        if spatial_score >= spatial_threshold:
            scored_pairs.append((i, j, sim, spatial_score))

    if len(scored_pairs) < n_anchors:
        # 空间过滤太严格，降低阈值
        print(f"  MNN+Spatial: 阈值 {spatial_threshold} 仅剩 {len(scored_pairs)} 对，放宽至 0.0")
        scored_pairs = [(i, j, sim, 0.0) for i, j, sim in mnn_pairs]

    # 按组合分数排序 (sim * spatial_score)
    scored_pairs.sort(key=lambda x: x[2] * (0.5 + 0.5 * x[3]), reverse=True)
    scored_pairs = scored_pairs[:n_anchors * 3]

    print(f"  MNN+Spatial: {len(scored_pairs)} 个锚点对 (MNN={len(mnn_pairs)} → 空间过滤后)")
    return torch.tensor([(i, j) for i, j, _, _ in scored_pairs], dtype=torch.long)
