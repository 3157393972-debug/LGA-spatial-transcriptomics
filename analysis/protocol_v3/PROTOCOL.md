# Unified Rebuild Protocol v3 — 冻结条款

日期：2026-12-06
状态：依赖关系核查、代表性试运行、补充验证与批量启动门槛修复完成；全量训练须在新冻结 commit 与配置 SHA 下执行。论文未修改，历史资产只读。

## 1. 约束

1. 历史结果、脚本、cache、报告一律只读；新批次写入独立目录 `/root/autodl-tmp/UNIFIED_REBUILD_20261206/`。
2. 不根据论文已发表数值反调参数。ZCA、HVG scope、encoder sharing 等只按各表科学问题设定。
3. 新批次与历史批次不混算、不互相覆盖；所有正式数值必须可从逐条原始记录重算。

## 2. 五表数据依赖与最小重训范围

| 表 | 科学问题 | 表征生成链 | 可复用历史资产 | 最小重训范围（仅当要求训练图严格一致时） |
|---|---|---|---|---|
| Table 2 / S4 | construction mismatch | 12 h5ad → per-section 或 shared HVG → PCA50 → 图 → paired GraphSAGE → H_s/H_t | 54 个 `lat_indep_*.npz` 内部一致，但训练图是 index-dependent；发表数值生成源证据不足 | 9 pairs × 3 seeds × 2 conditions = **54 次 paired run** |
| Table 3 | independent-fit alignment | 12 h5ad → per-section HVG/PCA → 图 → 每切片独立 GraphSAGE → H | 36 个 `*graphsage_independent.npz` 可用；发表汇总源与 completion 注记冲突 | 12 sections × 3 seeds = **36 次切片拟合** |
| Table S1 | HVG 敏感性 | 同 Table 3 链，HVG 变量不同 | latent 可复用，但摘要源不足 | 已包含于 36 次拟合的重算变量，不需额外训练 |
| Table S2 | ZCA 条件触发 | 同 Table 3 链，后处理变量 | 27 个 pair JSON 可重算，但与论文值不符 | 不需要重训，重新后处理即可 |
| Table 3 正交补全 | completion 对照 | 对齐阶段变量 | 无 minimum-change 结果源 | 不需要重训，按 numerical-SVD 与 minimum-change 两套分别后处理 |

结论：**没有必须立即执行的重训**。若要求训练图与 Protocol v2 严格一致，最小范围才是 54 + 36 次。

## 3. 冻结协议条款

- 图：stable-ID symmetric union-kNN，k=10，spot ID 字典序 tie-break；保存邻接 CSR、spot IDs、SHA256；spot 重排后 Jaccard 必须为 1.0。
- 种子：Python `random`、NumPy、Torch CPU/CUDA 全部在**模型构造前**设置（seedfix）；每 run 记录 seed。
- 对齐：默认 centered Procrustes；completion = numerical-SVD（`U @ Vt`，full matrices）；Oracle 用真实共享解剖类，Auto 用 donor-first depth 等宽 7 类。
- 方向：Source → Target 最近邻余弦标签迁移。
- LT 掩码：fixed common-class target mask（target 真类 ∈ source∩target 真类），评价前冻结，不受预测影响。
- Table 3 双评价人口：原论文口径 `legacy_all_annotated`（全部有效标注 target spots）与统一口径 `frozen_common_class` 同时报告；每条记录保存两种 population 的 spot 数、类别组成、mask SHA，BA 使用 `L1..L6,WM` 固定类集，缺失类跳过但必须记录，不得把缺失类当作 0 召回。
- 标签映射：全 12 张切片必须先用独立实现核对 `Layer_1..Layer_6/WM → L1..L6/WM`，确认无未映射有效标签、映射前后 spot 总数和各类计数一致；原始标签保留，不覆盖。
- Mdiag：逐 spot L2 归一化 → 真实共享类质心 → 对角余弦均值，分母 `+1e-8`。
- 统计：27 个 pair-seed 观测 mean ± sample SD（ddof=1）；供体层面配对差值 95% CI 用 t(df=2)=4.302652729911275，单独报告。
- 数据范围：训练输入只有表达 PCA、邻接图、MNN anchors（由表达计算）、seed、config；真值标签只在评价阶段读取。
- 代码版本：新目录 git 仓库固定 commit，脚本 SHA256 写入 effective_config。

## 4. 研究变量（不调参迎合历史数值）

- Table 2 / S4：`indep_hvg`（per-section HVG + shared encoder）、`indep_enc`（concat 后 joint HVG，子集回各切片，independent encoders）。对齐臂 G0 / G8 / G7；ZCA 关闭。两种条件都必须由 `--condition` 显式传入并写入逐条记录，不得硬编码为一种条件。
- Table 3 / S1 / S2：每切片独立拟合；对齐臂 N（no-ZCA）、C（conditional ZCA）、A（always ZCA）；Oracle/Auto 分组；completion 两套分开报告。
- Conditional ZCA 定义按证据更正（2026-12-06）：论文 Methods 与历史 Table 3/S1/S2 脚本均使用 **切片间归一化协方差距离** `dF(Σ_s,Σ_t)>τ=0.1`；v3 C 臂采用该定义。超参敏感性脚本的「单切片协方差 vs 单位矩阵」保留为 `C_control` 对照臂，禁止静默替换。两套规则都做 τ 边界验证。

## 5. 代表性试运行

- 唯一 run：D1，151507 → 151508，seed=42，condition=`indep_hvg`，paired GraphSAGE 500 epochs。
- 同一 latent 上评价 G0 / G8 / G7 / G8_ZCA，验证对齐与 ZCA 变量链。
- 统计链用历史只读 CSV 验证聚合代码，不生成新科学结论，不与试运行混算。

## 6. 验收（九项，必须全过）

1. spot 重排后邻接 Jaccard = 1.0；2. 邻接 SHA256 保存；3. 训练配置、种子、日志、latent SHA256 保存；4. 代码 git commit 固定且工作树干净；5. 训练/评价数据使用范围核对；6. LT 评价人口核对；7. Mdiag 与数学定义核对；8. 无数据泄露；9. 逐条原始记录独立重算一致。

## 7. 批量范围（试运行通过后另行确认，当前不执行）

- Table 2 / S4：2 conditions × 9 pairs × 3 seeds = 54 次 paired run。
- Table 3 / S1 / S2：12 sections × 3 seeds = 36 次独立切片拟合。
- 评价：每个 latent 按对应表的臂与变量输出逐条记录；27 pair-seed 汇总只在同一批次内进行。
- 图表映射：每个论文单元格由 `table_cell_mapping.csv` 指向结果文件 + 筛选条件 + 聚合公式；自动生成，禁止手填。

## 8. 真实数据验收 hotfix（2026-12-06，无科学变更）

- `src/protocol.py::write_json` 增加 ndarray/numpy scalar 的 JSON 转换；不改变任何配置、训练输入、图规则、对齐、评价指标或统计定义。
- `scripts/build_all_tables.py` 同时接受正式字段 `arm` 与旧字段 `code`，并写出 `completeness_report.json`；`--strict` 下任何空表立即 fail-fast。
- `scripts/collect_and_summarize.py` 在调用汇总器前强制核对 54 paired runs、36 independent runs、162+243 条记录与设计矩阵一一对应，并以 `--strict` 生成五表。
- `scripts/validate_label_mapping.py` 修正末行 `flush` 参数位置，脚本可正常退出。
- 回归测试：`tests/test_hotfix_20261206.py`，5 项全部通过。配置文件未改动，配置 SHA 保持 `7a127271dfe6844de410c87e33a65b02b1fe04ebc7777bf0ceba9bc31c1aa934`；仅代码 commit 推进。
