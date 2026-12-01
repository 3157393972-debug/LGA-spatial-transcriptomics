# 将论文主图规则改为 union-kNN：GPU 重算包

此页为 2026-11-28 Stage D 图规则重算的执行记录。当前投稿分析采用随后完成的中心化 Procrustes、固定目标评分人群联合运行；请从 [`docs/PROCRUSTES_DEFAULT_RELEASE.md`](../../docs/PROCRUSTES_DEFAULT_RELEASE.md) 查找当前图 2–4、Table 1、S1B、S7 和小鼠数值。Stage D 的配对对齐分数不是当前这些项目的最终数值。

此包生成独立的 union-kNN 代码副本，不覆盖旧代码或旧结果。两种方向只要任一方向存在 kNN 邻居关系，就计算一次无序点对表达相似度；空间核、Spearman 权重、最终对称化及其余训练与评分程序沿用已核验源码。输入清单锁定十二份人脑、两份小鼠 H5AD 的 SHA-256 和字节数。准备脚本先校验十九份源码，再输出含原件与新版 SHA-256 的清单。

## 在原 GPU 服务器上

把本 ZIP 上传至服务器并解压到 /root/autodl-tmp/；确认原归档 H5AD 文件仍位于以下目录。新运行的结果目录必须不存在或为空：

    cd /root/autodl-tmp
    unzip union_primary_stage_d_20261128.zip
    DATA_DIR=/root/autodl-tmp/j \
    MOUSE_DIR=/root/autodl-tmp/mouse_brain \
    OUTPUT_ROOT=/root/autodl-tmp/union_primary_stage_d_out_20261128 \
      bash union_primary_stage_d_20261128/RUN_STAGE_D_UNION.sh

如实际目录不同，只改命令中的 DATA_DIR、MOUSE_DIR、OUTPUT_ROOT。不要改输入文件名。命令首先执行离线图规则测试和十四份输入 SHA 核验；任一不通过即停止。随后依次产生三供体配对结果、Donor 1/2 各九份新 latent NPZ、S1B 汇总、九对独立拟合与 minimum-change S8 数字、Figure 5 诊断、Figure 6 GCN-AE、Table 1 GraphSAGE 基线/Harmony、小鼠结果。日志位于 OUTPUT_ROOT/logs/。完成后输出 union_primary_stage_d_out_20261128.tar.gz 及其 SHA-256。

请把完整结果 tar.gz 和屏幕显示的 SHA-256 交回；如果停止，交回 logs/ 中最后一个步骤的日志及 input_checks.log。不要把旧 union_full9_out_20261127.tar.gz 当成新主图表结果。

## 当前结果归属

Stage D 结果保留作为 union-kNN 构图重跑与后续独立拟合、Figure 5、Figure 6 GCN-AE、Table 1 GraphSAGE baseline/Harmony 等分析的来源。当前配对默认方法、S1B、S7 和小鼠分数已用各自冻结输入重新评估，见 `results/donor_axis/` 及上述当前版本说明。PCA、随机投影、VAE、STAligner、PASTE 的非 GraphSAGE 构图实验仍按各自入口和产物报告。
