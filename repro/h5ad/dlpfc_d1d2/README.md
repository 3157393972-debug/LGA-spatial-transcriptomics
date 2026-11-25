# D1/D2 DLPFC H5AD 重建转换器与核对报告（2026-11-20）

## 性质声明（重要）

现存 D1/D2 八个 H5AD 的**原始写入脚本未在归档中定位**。本包提供的是一个
**重建并验证过的转换程序（rebuilt-and-verified converter）**：依据现存中间件
和归档 H5AD 的实际 schema 重新编写，在存档中间件上复现了归档 H5AD 的全部内容。
这**不等同于找回了当年遗失的原脚本**；回复信与协议表中须按此表述。

## 输入链条及已找回的上游脚本

```
spatialLIBD spot-level SCE（历史服务器 Rdata，或公开 fetch_data(type="sce")）
  → 归档 dlpfc_<sid>_raw.rds（counts 矩阵 / coords / layer_labels / sample_id；
     按 SCE 原始列序提取；RDS 不单独保存基因 ID 或真实 barcode）
    → dlpfc_<sid>_counts.mtx（genes × spots，spot 顺序保持；列和与 RDS 一致）
      dlpfc_<sid>_coords.csv（imagerow, imagecol）
      dlpfc_<sid>_labels.csv（layer；空白 = 未标注，NA）
        → code/dlpfc_mtx_to_h5ad.py 重建 AnnData H5AD

基因符号通过单独核验的 10x 特征表按位置赋予；可配置导出程序另外写出
SCE 基因 ID 与 spot barcode/原始列号，供公开来源重跑时校验。
```

已找回实际生产的 `historical_upstream/extract_donors_v2.R` 与
`historical_upstream/rds_to_csv_v3.R`，对应日志逐切片记录的 8 个 spot 数
与归档输入一致。前者以 `which(sce$sample_name == sid)` 保持 SCE 列顺序，
后者直接保留 RDS 中 counts 列、coords/labels 行顺序。另提供可配置路径的
`code/public_sce_to_intermediates.R`，执行相同的提取与写出操作，并导出
每个切片的 SCE 原始列号和 barcode 供审计。

历史 SCE 被保存为服务器本地 `Human_DLPFC_Visium_sce.Rdata`，大对象没有
随本包交付。公开 `spatialLIBD::fetch_data(type="sce")` 提供 33,538 × 47,681
spot-level SCE 的获取途径，但尚未在本工作区比较该公开下载对象与历史
Rdata 的完整内容或哈希。因此重建的八份 H5AD 已逐字节验证，而从**新下载**
的公开 SCE 完整回跑仍是最终发布前的检查项。历史 Python 文件
`csv2h5ad.py` 使用旧样本命名，不能直接用于八个数值 section ID；此处的
`dlpfc_mtx_to_h5ad.py` 是重建并验证过的 H5AD 写出器。

- 基因符号：公开 10x 特征表 `name` 数组（八切片共用同一张特征表，已逐片核验
  一致），按位置对齐 MTX 基因轴；重复符号第二次出现追加 `-1` 消歧（24 个特征），
  与归档 H5AD 的 `var_names` 完全一致。特征表快照见 `code/dlpfc_feature_names.json`。
- spot 索引：合成 `spot_{i}_{sid}`，与归档 H5AD 一致（归档输入未保留真实 barcode）。
- 标签：categorical；类别取规范顺序（Layer_1…Layer_6, WM）与本切片观测值的交集；
  未标注 spot 保留为 NaN。
- `X`：原始 UMI 计数，CSR，spots × genes，int64；无额外 layers / uns / 其他 obsm。
- `obsm['spatial']`：float32，`[imagerow, imagecol]`。

## 核对结果（重建 vs 归档原件）

核对脚本 `code/verify_rebuilt_h5ad.py` 逐切片比较：矩阵形状、X 逐元素相等
（nnz / 总和 / 差值非零元）、基因顺序、spot 索引顺序、标签及 NaN 位置、类别集合、
spatial 坐标、逐 spot 与逐基因计数总和。完整机器可读结果见
`reports/verify_report.json`。

| 切片 | 形状 (spots × genes) | nnz | 总 UMI | 内容一致 | SHA256 一致 |
|---|---|---|---|---|---|
| 151507 | 4226 × 33538 | 5,959,380 | 10,955,668 | ✓ | ✓ |
| 151508 | 4384 × 33538 | 5,222,930 | 9,325,211 | ✓ | ✓ |
| 151509 | 4789 × 33538 | 6,867,490 | 12,243,054 | ✓ | ✓ |
| 151510 | 4634 × 33538 | 6,341,887 | 11,356,262 | ✓ | ✓ |
| 151669 | 3661 × 33538 | 6,591,121 | 13,823,583 | ✓ | ✓ |
| 151670 | 3498 × 33538 | 5,859,140 | 12,007,005 | ✓ | ✓ |
| 151671 | 4110 × 33538 | 7,638,281 | 16,042,438 | ✓ | ✓ |
| 151672 | 4015 × 33538 | 7,059,657 | 14,590,115 | ✓ | ✓ |

- 八个切片**内容全部一致**；本次重建文件与归档原件连字节/SHA256 也相同
  （扫描py 写入确定性 + 相同 dtype/顺序/默认压缩）。归档原件的 SHA256 与仓库
  `data/paper1_input_manifest.json` 记录逐一吻合。
- 说明：H5AD 容器元数据/压缩本可能导致 SHA 不同；本次是实测相同，不把“SHA 相同”
  作为对原始脚本身份的推断依据。
- 预处理说明：归档 H5AD 只存原始计数，HVG/PCA 等预处理在下游运行时完成；
  X 逐元素相等即保证下游确定性预处理结果一致。审计已记录 X 为非负整数 UMI 计数
  签名（min=1、无负值、library size 分布合理）。

## 复现命令

```bash
# 1) 从归档 SCE 或空间 LIBD 的公开 spot-level SCE 导出中间件
Rscript code/public_sce_to_intermediates.R archive \
  /path/to/Human_DLPFC_Visium_sce.Rdata /path/to/intermediates
# 或：Rscript code/public_sce_to_intermediates.R public - /path/to/intermediates

# 2) 重建（输出到独立目录，不覆盖归档原件）
python3 code/dlpfc_mtx_to_h5ad.py \
  --data-dir /path/to/intermediates \
  --sidecar code/dlpfc_feature_names.json \
  --sce-gene-ids /path/to/intermediates/sce_gene_ids.txt \
  --out-dir /path/to/rebuilt \
  --report reports/build_report.json

# 3) 逐切片核对归档原件
python3 code/verify_rebuilt_h5ad.py \
  --orig-dir /path/to/archived \
  --rebuilt-dir /path/to/rebuilt \
  --manifest <repo>/data/paper1_input_manifest.json \
  --report reports/verify_report.json
```

## D3（151673–151676）另行记录

D3 不使用本转换器。其公开 10x 数据、层标注、位置表、归档派生的有序 barcode 清单、
重建程序及逐字段比对报告见 `../dlpfc_d3/`。归档行序不能由已测试的公开文件顺序
单独推导；重建内容一致不等于找回原始写入脚本。D3 归档中另有未由公开 10x 输入
再生的 scVI/cell2location 字段，所检查的 LGA 分析未读取这些字段。
