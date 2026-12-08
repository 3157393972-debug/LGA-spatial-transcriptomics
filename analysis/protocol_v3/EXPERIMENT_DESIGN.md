# 统一协议 v3 — 实验设计矩阵与批量运行清单

冻结日期：2026-12-06。状态：补充验证阶段。**未启动全量训练。**

## 1. 设计矩阵（研究问题不被统一协议改写）

| 实验 | 研究目的 | 研究变量（唯一允许变化） | 控制变量（全部冻结） | 评价指标 | 统计单元 |
|---|---|---|---|---|---|
| Table 2 / S4 `indep_hvg` | per-section HVG + shared encoder 下，切片构建差异是否造成 latent 不兼容 | 对齐臂 G0(before) / G8(oracle) / G7(auto)；与 `indep_enc` 条件对照 | stable-ID union-kNN k=10；500 epochs；PCA50；seedfix；centered Procrustes；numerical-SVD；Source→Target；frozen common-class mask；ZCA 关闭 | LT、Mdiag | 27 pair-seed；mean ± sample SD；3 donor 配对差 CI |
| Table 2 / S4 `indep_enc` | shared HVG + independent encoders 下的同一问题 | 同上 | 同上（仅 HVG scope 与 encoder sharing 按本条件定义变化） | LT、Mdiag | 同上 |
| Table 3 GraphSAGE | 切片独立拟合（无跨切片训练目标）时，post-hoc 几何对齐能否改善迁移 | 对齐臂 B(no align) / N(no-ZCA) / C_v3(conditional τ=0.1) / A(always ZCA)；Oracle vs Auto 分组 | 36 次独立切片拟合；stable-ID union-kNN k=10；500 epochs；per-section seedfix；无 anchors、无跨切片 loss；numerical-SVD；Source→Target | 主：all-annotated LT + BA（保留原论文口径）；对照：frozen common-class LT + BA | donor 均值（每 donor 9 pair-seed）→ 3 donor 非加权均值；配对差 CI df=2 |
| Table S1 | Table 3 的供体层展示，不改研究问题 | donor（D1/D2/D3） | 与 Table 3 完全相同 | Baseline / Auto,ZCA / Auto,no-ZCA / Oracle / ΔLT | 每 donor 9 pair-seed 均值 |
| Table S2 | conditional-ZCA comparator 的 pair 层行为 | 9 section pair；3 seeds | 与 Table 3 C_v3 臂完全相同 | LT、ΔLT、BA | 每 pair 3 seeds 均值 |
| Table S6 / S9 completion | 正交补全非唯一性是否影响结论 | numerical-SVD vs minimum-change（两套分开报告） | 同一冻结 latent、同一臂、同一 mask | LT、BA | 按原表口径；不与主表混算 |

明确禁止：根据论文数值调整 HVG 数、epochs、种子、τ、k、mask 或删除不利记录。

## 2. 可复用表征审计（实际文件与哈希）

| 资产 | 数量 | 唯一文件 SHA | 唯一 H 内容摘要 | 训练证据 |
|---|---|---|---|---|
| `/root/autodl-tmp/PAPER2_IDENT/cache/lat_indep_*.npz` | 54 | 54 | 54 | 2 条件 × 9 pair × 3 seed；每个 latent 独立，无复用 |
| `/root/autodl-tmp/BIB_PAPER1_INDEPENDENT_FULL_9PAIRS/*graphsage_independent.npz` | 36 | 36 | 36 | 12 切片 × 3 seed；npz `epochs=500`；72 个 loss JSON（含 PCA 对照） |

结论：历史资产可复用为**后处理输入**，但训练期图规则是历史 index-dependent，与 v3 stable-ID union-kNN 不同。要求训练图严格一致时，必须重训；仅要求后处理可复核时可复用，但发表汇总仍无法由存档逐条记录复现。

## 3. 运行次数拆分

| 类别 | Table 2 / S4 | Table 3 / S1 / S2 |
|---|---|---|
| 计划运行（run） | 2 × 9 × 3 = **54** paired runs | 12 × 3 = **36** 切片拟合 |
| 实际模型训练次数（严格图一致时） | **54**（每次一对一切） | **36**（每次一切片） |
| 后处理次数（同一 latent 上评价臂） | 54 × 3 = **162** 正式记录（G0/G8/G7）；加 ZCA 对照为 216 | 27 pair-seed × [B(1) + N(2) + C_v3(2) + A(2) + C_control(2)] = **243** |
| 复用历史 latent 时训练次数 | **0** | **0** |
| 统计汇总入口 | `scripts/build_all_tables.py --t2-raw ...` | `scripts/build_all_tables.py --t3-raw ... --t3-mask legacy_all_annotated_LT` |

## 4. 最小重训范围与依据

- 若目标是**发表数值可逐条复核**：先重新后处理即可（54 / 36 次训练可复用），但历史发表汇总与存档记录不匹配的问题仍需单独处理。
- 若目标是**训练图与 v3 严格一致**：最小范围为 54 paired + 36 independent = **90 次训练**。理由：stable-ID union 与历史 index-dependent 图的 source 无向边差 72、target 差 39，最大权重差约 0.0996/0.0995，不能视为同一资产。
- 不重训 PCA、mouse、Harmony、STAligner、PASTE 等无关实验。

## 5. 正式批量运行清单（待批准，未执行）

1. `54` × `trial_run.py`（2 conditions × 9 pairs × 3 seeds），每 run 写独立目录、邻接 SHA、配置、种子、日志、latent SHA。
2. `36` × `trial_independent.py`（12 sections × 3 seeds），每 run 写单切片 latent、loss JSON、邻接 SHA。
3. 逐条记录：Table 2 `162` 行；Table 3 `243` 行（含 C_control 对照臂）。
4. 汇总：`scripts/build_all_tables.py` 自动生成 Table 2 / S4 / 3 / S1 / S2 与 `table_cell_mapping.csv`。
5. 验收：每 run 九项、每表逐单元格映射、无手填、无历史混算。

## 6. 不调整项

- 不以论文 LT/ΔLT 为优化目标；不按 LT 表现改超参、筛选种子或删除记录。
- 历史论文数值只作为 `published_value: audit_anchor_only` 写入映射，不参与计算。
- 新旧批次分目录归档，不覆盖历史资产。

## 7. 批量启动门槛的冻结实现

1. `scripts/validate_label_mapping.py` 必须在 12 张切片上通过，独立复算标签映射与类别计数。
2. Table 3 每条记录必须同时保存 `legacy_all_annotated_LT/BA` 与 `LT/frozen_BA` 两套指标、两套 population 的 spot 数/类别组成/mask SHA。
3. `scripts/run_batch.py` 是唯一正式批量入口，固定执行 `54` 个 paired run 与 `36` 个独立切片拟合；`--dry-run` 不改变任何文件。
4. `scripts/posthoc_independent.py` 从 36 个冻结单切片 latent 生成 243 条 Table3/S1/S2 记录，不重复训练。
5. `scripts/collect_and_summarize.py` 校验 162 + 243 = 405 条正式记录并调用五表自动生成入口。
