# D3（151673–151676）来源核验报告（2026-11-20）

## 结论概览

D3 四个 H5AD 的**计数矩阵、spot 子集、层标签、空间坐标、基因轴**已逐条码对齐到
明确公开来源并核验一致。唯一未复原的是归档文件内部的 **spot 行序**（见末节）；
内容核验按条码进行，不依赖行序。

这是来源核验记录，不是对遗失写入脚本的复原声明。

## 公开来源

| 内容 | 来源 | 版本/哈希 |
| --- | --- | --- |
| 计数矩阵 | 10x Spatial DLPFC `filtered_feature_bc_matrix.h5`，`https://spatial-dlpfc.s3.us-east-2.amazonaws.com/h5/<ID>_filtered_feature_bc_matrix.h5`（官方矩阵 SHA 记录于服务器 `_prov2/dl3.sh`） | 官方存档 `_prov2/final/<ID>.h5` |
| spot 子集 + 层标签 | LIBD HumanPilot/spatialLIBD 人工层标注，基准仓库镜像：`https://github.com/prabhakarlab/Banksy_py`，`data/DLPFC/barcode_level_layer_map.tsv` | SHA256 `b5d81f0e61810bb74d8a02495eda8f84e0eb9335211dcdd03513d747036e5ca9`（47,329 行，12 切片） |
| 空间坐标 | 同仓库 `data/DLPFC/<ID>/tissue_positions_list.txt`（10x spatial 文件夹导出） | 各文件 SHA256 见 `reports/d3_provenance_report.json`，与 GitHub `main` 副本逐字节一致 |
| 基因符号 | 公开 10x 特征表 `name`，位置对齐；重复符号第二次出现加 `-1` 消歧（24 个） | 特征表快照随 D1/D2 重建包 `dlpfc_feature_names.json` |

## 核验结果（逐切片，按条码对齐）

| 切片 | 归档 spot | 官方矩阵 spot | 标注表 spot | X 非零元差 | 标签不一致 | 坐标最大差 | 坐标轴序 | 基因轴一致 |
|---|---|---|---|---|---|---|---|---|
| 151673 | 3611 | 3639 | 3611 | 0 | 0 | 0.0 | col,row（交换） | ✓ |
| 151674 | 3635 | 3673 | 3635 | 0 | 0 | 0.0 | col,row（交换） | ✓ |
| 151675 | 3566 | 3592 | 3566 | 0 | 0 | 0.0 | col,row（交换） | ✓ |
| 151676 | 3431 | 3460 | 3431 | 0 | 0 | 0.0 | col,row（交换） | ✓ |

- **spot 子集**：归档 spot 集合 == 标注表条码集合（双向差集为空）；官方矩阵中
  未进入标注表的 spot：151673 28、151674 38、151675 26、151676 29。这些 spot
  计数与检出基因数偏高，不是低质量 QC 剔除，而是未被人工标注的 spot。
- **标签**：标注表 `L1…L6/WM` 映射为 `Layer_1…Layer_6/WM`，四切片零不一致。
- **坐标**：归档 `obsm['spatial']` = 位置表 `[pxl_col_in_fullres, pxl_row_in_fullres]`
  （相对标准 row,col 布局交换两轴），fullres 像素量程；逐点最大差 0.0。所有保留
  spot `in_tissue=1`。
- **计数**：在保留子集上与官方 filtered 矩阵逐元素相等（nnz 差 0、最大差 0.0）。

## 有序 barcode 清单与行序分析（2026-11-21 补充）

内部核验包的完整 `d3_ordered_barcodes_<sid>.csv` 按**归档行序**导出四个切片的
spot 清单，字段包括 barcode、标签、坐标和计数摘要。公开发行树仅保留
`../../data/ordered_barcodes/d3_ordered_barcodes_<sid>.csv` 中的**一列 barcode**，
按原行序排列；`obs_name` 可由 `barcode-<sid>` 重建。它来自归档 H5AD 本身，
不是从公开来源推导出来的。标签和坐标从上表所列公开来源按 barcode 获取，
原始完整核验清单不随代码公开。

`reports/d3_order_analysis.json` 记录两类核验：

1. **按条码重建输入**：以官方矩阵计数、标注表标签、公开位置表坐标，按清单条码对齐，
   四切片 X 非零元差 0、最大差 0.0、标签不一致 0、坐标最大差 0.0。
2. **公开候选顺序比对**：将归档行序与官方 h5 顺序、标注表文件顺序、位置表文件顺序、
   条码字典序、空间 (row,col) 排序、Banksy 原始矩阵顺序（仅 151673 有存档）逐一比对。
   四切片均**无任一候选复现归档行序**（位置精确匹配率 ≈ 0，Spearman ρ 接近 0 或为负）；
   `order_reconstructable_from_public = false`。

### 行序边界与受影响范围（保守表述）

- **按条码不变的部分**：计数向量、标签、坐标、基因轴；在嵌入与条码配对固定后，
  ZCA/Procrustes 代数计算与按标签/条码的 LT 评分不依赖行序。
- **可能依赖行序的部分**：按行索引打破平局的 kNN 边选择；固定种子下的 minibatch/
  训练轨迹；任何假定归档行位置的索引查找。
- **受影响的归档 D3 结果**：Table 1 的 D3 各行（STAligner 三对；Baseline/Harmony/
  Oracle-GS 与 PCA 代表对；PASTE D3 代表对）、Figure 6 三个 D3 对 × 四范式、
  独立臂 18 条 D3 记录（三对 × GS/PCA × 三种子）。
- 我们**未**用仅含公开来源的重建输入重跑上述 D3 结果；在缺少归档行序参考的前提下，
  不得声称这些归档数字可从公开输入精确回放。若以归档有序 barcode 清单作为行模板
  重建 H5AD，内容与行序可对齐归档；清单本身属归档派生参考。
- D3 坐标为 fullres 量程，与 D1/D2 的 lowres 量程属两套坐标框架；协议表须分别标注。

## 归档 H5AD 中的处理后槽位（公开来源无法再生）

与 D1/D2 仅含 `spatial` 的原始转换对象不同，D3 归档 H5AD 还携带上游处理产物：

| 槽位 | 形状/类型 | 说明 |
| --- | --- | --- |
| `obsm['X_C2L']` | spots × 75，float64 | cell2location 细胞类型映射嵌入；75 列与 `uns['CN_order']` 对应 |
| `obsm['X_scVI']` | spots × 50，float32 | scVI 隐变量 |
| `uns['CN_order']` | 长度 75 的字符串数组 | cell2location 细胞类型标签顺序 |
| `X` | CSR float32 | 计数（D1/D2 为 int64） |

这些嵌入由未归档的 cell2location/scVI 上游流程产生；公开 10x 矩阵、标注表与位置表
**不能**再生 `X_C2L`/`X_scVI`/`CN_order`。本包核验的是计数、标签、坐标与基因轴；
处理后槽位仅作结构记录，不声称可从公开输入重建。

## 复现命令

```bash
# 内容来源核验（计数/子集/标签/坐标/基因轴）
python3 code/verify_d3_provenance.py \
  --h5ad-dir <归档 H5AD 目录> \
  --official-dir <公开 filtered h5 存档目录> \
  --positions-dir <公开位置表下载目录> \
  --map-tsv <公开标注表下载路径>/barcode_level_layer_map.tsv \
  --sidecar <dlpfc_feature_names.json> \
  --report reports/d3_provenance_report.json

# 有序清单导出与行序候选比对
python3 code/d3_order_analysis.py \
  --h5ad-dir <归档 H5AD 目录> \
  --official-dir <公开 filtered h5 存档目录> \
  --positions-dir <公开位置表下载目录> \
  --map-tsv <公开标注表下载路径>/barcode_level_layer_map.tsv \
  --banksy-h5 <可选：151673 Banksy 原始矩阵 h5> \
  --out-dir <输出目录>
```
