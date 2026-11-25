# Table 1 GraphSAGE 行：先预检，再做新的可复核重算

原始 `run_harmony_graphsage.py` **不要直接启动**。当前论文 Table 1 表注要求每种子三次旋转，D1 Harmony 汇总三对、D2/D3 各一个代表对，baseline 各供体一个代表对；原脚本却循环归档配置中的十次旋转，对九对统一汇总，并让 baseline 与 Harmony 用不同评分人群。它只在全部完成时写一次 JSON，历史运行中断后没有持久结果。

`table1_graphsage_replay.py` 是新的重算入口：哈希核验归档源码和公开 H5AD 清单；使用归档训练函数、固定目标真标签共享类别评分人群、每种子三次匹配旋转；逐配对种子立即落盘。D1 运行三对，D2/D3 仅运行 AB。输出的新数值若与论文旧行不一致，须以新数值修改 Table 1，并在方法中说明重新分析的口径。此程序不声称复原未存档的旧 Table 1 运行。

在 GPU 服务器上解压整个包并进入包目录，保证以下文件可用：

- `--archive-dir`：本包 `archived/` 内的已核验归档三件套（`run_rotation.py`, `unified_experiment.py`, `code_versions.json`）。
- `--data-dir`：12 个 `dlpfc_<id>.h5ad`，如 `/root/autodl-tmp/j`。
- `--input-manifest`：本包从公开仓库固定提交提取八个必需切片哈希的 `table1_gs_input_manifest.json`。
- Python 包包括 `harmonypy`, `scanpy`, `torch`, `scikit-learn`；运行环境及脚本自身哈希写入结果 manifest。

```bash
python3 -m unittest test_table1_gs_replay -v
python3 table1_graphsage_replay.py \
  --archive-dir ./archived \
  --data-dir /root/autodl-tmp/j \
  --input-manifest ./table1_gs_input_manifest.json \
  --output /root/autodl-tmp/table1_gs_replay_20261120 \
  --preflight

# 仅完成 D1 AB 的 seed 42，检查输出的 3 个旋转及目标人数。
python3 table1_graphsage_replay.py \
  --archive-dir ./archived \
  --data-dir /root/autodl-tmp/j \
  --input-manifest ./table1_gs_input_manifest.json \
  --output /root/autodl-tmp/table1_gs_replay_20261120 \
  --max-runs 1

# 同一 manifest 下自动跳过已完成记录，跑完 15 个配对-种子训练。
python3 table1_graphsage_replay.py \
  --archive-dir ./archived \
  --data-dir /root/autodl-tmp/j \
  --input-manifest ./table1_gs_input_manifest.json \
  --output /root/autodl-tmp/table1_gs_replay_20261120 \
  2>&1 | tee /root/autodl-tmp/table1_gs_replay_20261120.log
```

交付 `manifest.json`、15 个配对-种子 JSON、`table1_gs_summary.json` 与完整日志。检查每条记录 3 个旋转、相同 `n_target`；Table 1 最终两个新行取 `table1_gs_summary.json` 的 D1/D2/D3 数值。`--max-runs 1` 之后应由同一脚本继续完整运行；修改脚本或环境后须换新输出目录。

另外，本轮已直接核验九个 S1B NPZ：公开数值脚本得到 45 条记录与五行汇总，和公开基准逐字段最大差值 0。STAligner 原始 JSON 的 D1/D2/D3 均值为 0.722491/0.801677/0.729010，与 2026-10-25 当前正文 Table 1 的 0.722/0.802/0.729 一致。
