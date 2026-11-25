# 小鼠 Sagittal-Anterior / Posterior H5AD 重建与核验（20261120）

## 口径声明

**重建并验证过的转换程序（rebuilt-and-verified converter）**：归档中未保留原始
H5AD 构建脚本，本包转换器是依据归档 H5AD 实测 schema 与本地 10x Visium 空间包
反推重建的；**不声称找回了当年的原始构建脚本**。两份重建文件与归档原件在
X、obs、var、`obsm['spatial']`、嵌入图像、scalefactors、metadata 上逐字段一致；
重建文件 SHA256 与归档容器不同（HDF5 写入非逐字节确定），SHA 差异已在
`reports/sha_report.json` 如实记录，不作为内容不一致的证据。

## 公开来源

10x Genomics Mouse Brain Serial Section 1：

- Sagittal-Anterior: https://www.10xgenomics.com/datasets/mouse-brain-serial-section-1-sagittal-anterior-1-standard-1-1-0
- Sagittal-Posterior: https://www.10xgenomics.com/datasets/mouse-brain-serial-section-1-sagittal-posterior-1-standard-1-1-0

本地原始包：`<section>_spatial/filtered_feature_bc_matrix.h5` +
`<section>_spatial/spatial/`（tissue_positions_list.csv、scalefactors_json.json、
hires/lowres 图像）。顶层 `anterior_filtered.h5` / `posterior_filtered.h5` 与空间包内
h5 逐字节相同（SHA256 `56078d8d…6656d5`，anterior）。

## 重建配方（与归档 schema 实测一致）

1. `sc.read_visium(<section>_spatial)`（读取 filtered h5 + spatial/，仅保留 in_tissue spot）；
2. `var_names_make_unique()`（重复基因符号第二次起追加 `-1`/`-2`… 消歧）；
3. 写出 H5AD。

归档 schema 要点：

- `X`：CSR float32，整数取值计数；`obsm['spatial']` 为 fullres 像素坐标，轴序
  `[pxl_col, pxl_row]`（相对 row,col 交换，与 D3 相同）；
- `obs`：`in_tissue, array_row, array_col`，索引为 barcode；
- `var`：`gene_ids, feature_types, genome`，索引为基因符号（消歧后无重复）；
- `uns['spatial']`：标准 read_visium 结构，含 `images`（hires/lowres）、`metadata`、
  `scalefactors`；无 layers、无预先标注的解剖层标签（伪分组由分析脚本在运行时生成）。

## 核验结果（reports/rebuild_verify_report.json）

| 切片 | 形状 (spots × genes) | nnz | 总 UMI | X 最大差 | spatial 最大差 | obs/var/scalefactors/metadata | 图像 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sagittal_anterior | 2695 × 32285 | 15,850,802 | 69,271,128 | 0.0 | 0.0 | 一致 | hires/lowres 形状与像素差 0.0 |
| sagittal_posterior | 3355 × 32285 | 15,846,202 | 60,547,200 | 0.0 | 0.0 | 一致 | hires/lowres 形状与像素差 0.0 |

归档原件 SHA256 与仓库 `paper1_input_manifest.json` 逐一吻合：

| 切片 | 归档 SHA256 | 归档大小 (bytes) | 重建 SHA256 |
| --- | --- | --- | --- |
| sagittal_anterior | `46f70dd0c87e3711280896c6fa558de70decc96f996b0a85adcbe8b212baada3` | 182,687,570 | `f5ce0890…6aef57` |
| sagittal_posterior | `836302dea73aee5a9b77979a22e4ccbaabf551e22004781f8bfd1391cc830c6d` | 182,702,594 | `cad4e82f…11859` |

## 文件

- `code/mouse_visium_to_h5ad.py`：重建转换器（CLI：`--visium-dir`、`--out`）。
- `code/verify_mouse_h5ad.py`：归档 vs 重建逐字段核验（CLI：`--archived`、`--rebuilt`、`--report`）。
- `reports/rebuild_verify_report.json`：两切片全字段比对记录。
- `reports/sha_report.json`：归档/重建文件 SHA256 与图像比对。

## 边界

- 60th percentile 坐标过滤、凸包深度轴、Louvain 伪分组与 `layer_guess_reordered`
  均为分析脚本运行时步骤，不属于 H5AD 构建；本包不覆盖分析流程复现。
- 本核验基于本地 10x 空间包；若需从 10x 官网重新下载，应先核对下载 h5/位置表与
  本地副本哈希一致，再执行重建。
