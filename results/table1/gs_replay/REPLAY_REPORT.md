# Table 1 GraphSAGE 两行：口径修正后的新重算报告（2026-11-20）

## 1. 性质声明（重要）

本包**不是**对旧 Table 1 运行的精确回放。旧脚本 `run_harmony_graphsage.py`
与当前表注口径不一致（10 次旋转、九对统一汇总、baseline 与 Harmony 使用不同的
LT 评分人群），且其结果 JSON 从未落盘；按要求**未启动该旧脚本**。

本包是按修正后口径（见 `code/README` 与表注）在 GPU 上重新训练、逐记录落盘的
**新重算**。若新数值与正文不同，以新结果为准修改表格，不称其为旧结果回放。

## 2. 固定口径

- 配对：D1 = 151507→151508、151508→151509、151509→151510；D2 = 151669→151670；
  D3 = 151673→151674。
- 种子：42 / 123 / 456；每记录 3 次旋转。
- 评分人群：目标切片中真标签在来源切片也出现的 spots；baseline 与 Harmony **相同**。
- baseline_GS：每供体仅取首对三种子均值；harmony_GS：取该供体全部配对-种子均值。
- 训练配置与冻结值见归档 `archived/code_versions.json` 与重算脚本默认值
  （n_communities 7、input 50、hidden 64、output 32、temperature 0.18、
  n_hvg 2000、n_pca 50、spatial_k 10、mnn_k 10、mnn_top_pct 0.05；
  anchor 5.0 / domain 0.3 / community 0.3 / laplacian 0.01 / entropy 0.03 /
  balance 0 / cst_entropy 0.01 / mu_align 0.2；lr 1e-3、wd 1e-4、500 epochs、
  grad_clip 1.0）。

## 3. 旧表值 vs 新重算值（LT，三种子/三旋转均值）

| 方法 | 供体 | 正文旧值 | 新重算（全精度） | 新值（三位小数） | 判定 |
|---|---|---|---|---|---|
| Baseline GraphSAGE | D1 | 0.188 | 0.1374236 | **0.137** | **需改表** |
| Baseline GraphSAGE | D2 | 0.484 | 0.4837465 | 0.484 | 一致 |
| Baseline GraphSAGE | D3 | 0.126 | 0.1264558 | 0.126 | 一致 |
| Harmony GraphSAGE | D1 | 0.195 | 0.1945898 | 0.195 | 一致 |
| Harmony GraphSAGE | D2 | 0.499 | 0.4991865 | 0.499 | 一致 |
| Harmony GraphSAGE | D3 | 0.123 | 0.1233991 | 0.123 | 一致 |

结论：仅 **Baseline GraphSAGE D1** 一格由 0.188 更新为 **0.137**；其余五格
三位小数与现行正文一致。

## 4. 逐记录结果（均值）

| 配对 | 种子 | baseline_LT | harmony_LT | n_target |
|---|---|---|---|---|
| 151507→151508 | 42 | 0.2039 | 0.2174 | 4379 |
| 151507→151508 | 123 | 0.0800 | 0.0820 | 4379 |
| 151507→151508 | 456 | 0.1283 | 0.1599 | 4379 |
| 151508→151509 | 42 | 0.1483 | 0.1254 | 4786 |
| 151508→151509 | 123 | 0.1796 | 0.1683 | 4786 |
| 151508→151509 | 456 | 0.2195 | 0.2721 | 4786 |
| 151509→151510 | 42 | 0.3756 | 0.3763 | 4593 |
| 151509→151510 | 123 | 0.1748 | 0.1698 | 4593 |
| 151509→151510 | 456 | 0.1784 | 0.1801 | 4593 |
| 151669→151670 | 42 | 0.4520 | 0.4736 | 3483 |
| 151669→151670 | 123 | 0.5620 | 0.5767 | 3483 |
| 151669→151670 | 456 | 0.4373 | 0.4472 | 3483 |
| 151673→151674 | 42 | 0.1620 | 0.1524 | 3635 |
| 151673→151674 | 123 | 0.0800 | 0.0876 | 3635 |
| 151673→151674 | 456 | 0.1374 | 0.1302 | 3635 |

每条记录含 3 次旋转原始 LT（见 `results/<pair>_seed<seed>.json`）；同一记录内
baseline 与 harmony 的 `n_target` 完全一致。

## 5. 校验

- 15 条配对-种子记录齐全，每条 3 旋转；本地由逐记录值复算汇总，与
  `results/table1_gs_summary.json` 逐字段一致（误差 < 1e-12）。
- 归档三件套 SHA256 与包内清单一致；预检 8 个 H5AD 哈希与输入清单一致。
- 运行环境：Tesla T4 32GB，Python 3.10.12 / numpy 2.2.6 / torch 2.5.1+cu124 /
  scanpy 1.11.5 / sklearn 1.7.2 / harmonypy 2.0.0（详见 results/manifest.json）。

## 6. 复现命令

```
python3 code/table1_graphsage_replay.py \
  --archive-dir ./archived --data-dir <h5ad 目录> \
  --input-manifest code/table1_gs_input_manifest.json \
  --output <结果目录>            # 续跑：已有记录自动跳过，不覆盖旧产物
```

冒烟：追加 `--max-runs 1`。协议测试：`python3 code/test_table1_gs_replay.py`。
