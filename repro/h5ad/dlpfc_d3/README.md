# D3（151673–151676）公开数据→H5AD 重建入口与核对（2026-11-21）

> 状态：**四切片已在复现服务器上批量构建并逐字段核对通过**
> （`reports/d3_rebuild_verify_summary.json`，`all_content_match = true`）。
> 核对范围仅限本包记录的字段；处理后槽位与未重跑结果见「边界」。

## 性质声明（重要）

D3 归档 H5AD 的**原始写入脚本未在归档中定位**；`obsm['X_C2L']`、`obsm['X_scVI']`、
`uns['CN_order']` 由未归档的 cell2location/scVI 上游流程产生，公开来源无法再生。
本包提供的是一个**重建并验证过的转换程序（rebuilt-and-verified converter）**：
依据公开 10x 矩阵、LIBD 标注表、公开位置表与共享特征表，按**归档行序清单**
（归档派生参考，非公开推导）重建可由公开输入复现的字段（X、obs 标签、var 基因轴、
spatial 坐标、spot 行序）。这不等同于找回当年遗失的原脚本。

## 输入链条

```
公开 10x filtered_feature_bc_matrix.h5
  （https://spatial-dlpfc.s3.us-east-2.amazonaws.com/h5/<ID>_filtered_feature_bc_matrix.h5）
LIBD 公开人工层标注 barcode_level_layer_map.tsv（从公开来源下载；L1…L6/WM → Layer_1…Layer_6/WM）
公开 tissue_positions_<ID>.txt（从公开来源下载；fullres，[pc, pr] 轴序）
共享 10x 特征表快照 ../dlpfc_d1d2/code/dlpfc_feature_names.json（重复符号追加 -1 消歧）
最小归档行序清单 ../../../data/ordered_barcodes/d3_ordered_barcodes_<ID>.csv（仅 barcode）
  → code/d3_public_to_h5ad.py 重建 AnnData H5AD
```

- spot 索引：按归档 `obs_names` 格式 `<plain-barcode>-<sid>` 从清单唯一的
  `barcode` 列生成；行序就是 CSV 中的行序。此最小公开清单不携带归档标签或坐标。
- 标签：从公开标注表按 barcode 连接，存为 categorical，类别为规范集合
  Layer_1…Layer_6, WM。与归档标签的一致性由随附逐字段核对报告记录；
  最小清单本身不能进行该项交叉断言。
- `X`：公开矩阵在保留子集上的 UMI 计数，CSR，float32（与归档 D3 dtype 一致）。
- `obsm['spatial']`：int64，`[pxl_col_in_fullres, pxl_row_in_fullres]`。
- **不写入** `X_C2L` / `X_scVI` / `CN_order`；核对脚本将其列为 expected-absent，
  并检查重建对象是否携带归档之外的额外 obsm/uns。

## 核对项（code/verify_d3_rebuilt_h5ad.py）

逐切片比较归档原件与重建对象：形状、obs 名与行序、var 名、obs 列、标签取值与
NaN 位置、类别集合、spatial 坐标最大差、X 逐元素最大差、nnz、总计数、dtype、
逐 spot/逐基因总和；处理后槽位单列记录为「归档存在 / 重建缺失（预期）」。

## 核对结果（重建 vs 归档原件，2026-11-21，复现服务器）

| 切片 | 形状 (spots × genes) | nnz | 总 UMI | 行序/标签/var | X 最大差 | 坐标最大差 | 内容一致 |
|---|---|---|---|---|---|---|---|
| 151673 | 3611 × 33538 | 7,973,081 | 16,615,402 | ✓ | 0.0 | 0.0 | ✓ |
| 151674 | 3635 × 33538 | 9,805,490 | 21,501,734 | ✓ | 0.0 | 0.0 | ✓ |
| 151675 | 3566 × 33538 | 6,445,619 | 12,835,159 | ✓ | 0.0 | 0.0 | ✓ |
| 151676 | 3431 × 33538 | 6,645,713 | 13,289,763 | ✓ | 0.0 | 0.0 | ✓ |

- 四切片 `content_match = true`：obs 名与归档行序、标签取值与类别集合、var 名、
  X 逐元素、spatial 坐标、逐 spot/逐基因总和全部一致；重建对象无额外 obsm/uns。
- 归档原件 SHA256 与仓库 `data/paper1_input_manifest.json` 记录逐一吻合
  （见 `reports/archived_sha256.txt`）。
- 重建容器 SHA256 与归档**不同**（`reports/rebuilt_sha256.txt`）：HDF5 写入的
  容器元数据/压缩非逐字节确定；本结论为内容一致，不据此推断原始脚本身份。
- 处理后槽位 `X_C2L` / `X_scVI` / `CN_order` 在归档存在、重建缺失（预期），
  未从公开输入再生。

## 复现命令

```bash
# 1) 重建（输出到独立目录，不覆盖归档原件）
python3 code/d3_public_to_h5ad.py \
  --official-h5 <公开 filtered h5 存档>/<sid>.h5 \
  --map-tsv <公开标注表下载路径>/barcode_level_layer_map.tsv \
  --positions-txt <公开位置表下载路径>/tissue_positions_<sid>.txt \
  --feature-json ../dlpfc_d1d2/code/dlpfc_feature_names.json \
  --ordered-csv ../../../data/ordered_barcodes/d3_ordered_barcodes_<sid>.csv \
  --sample-id <sid> --out <重建输出>/dlpfc_<sid>.h5ad

# 2) 逐切片核对归档原件
python3 code/verify_d3_rebuilt_h5ad.py \
  --archived <归档原件>/dlpfc_<sid>.h5ad \
  --rebuilt <重建输出>/dlpfc_<sid>.h5ad \
  --report reports/verify_<sid>.json
```

## 边界

- 归档行序只能由归档清单模板对齐；公开候选顺序（官方 h5、标注表、位置表、
  字典序、空间排序、Banksy 原始矩阵）均不能复现归档行序，详见来源核验包
  `d3_provenance_20261120` 的 `reports/d3_order_analysis.json`。
- 本入口不重跑任何受影响的归档 D3 结果（Table 1 D3 各行、Figure 6 D3 对、
  独立臂 D3 记录）；这些仍以归档数值为准，不得声称公开输入精确回放。
