# 将论文主图规则改为 union-kNN：GPU 重算包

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

## 修稿边界

上述命令覆盖读取被修正图的主要训练入口；受图规则影响的旧数值在重新汇总、核对前不得继续作为新版主结果。Figure 2–4 和 Table 1 的 LGA-GraphSAGE 行应从新 paired JSON 重算；S1B 使用新 NPZ；S8/S9 使用新 independent_canonical；Figure 5 的 GraphSAGE 臂、Figure 6 的 GCN-AE 臂和鼠脑结果取各自新输出。PCA、随机投影、VAE、STAligner、PASTE 不调用这条图构建规则，按各自原入口保留。

Table S7 的两个配对训练完成法对照须从本包新导出的 D1/D2 嵌入重算；本命令只导出它们，没有填入旧表的 LT。收到服务器结果后，先重算 S7，再统一更新正文、图表、补充材料、回复信和固定发布版本。当前投稿包仍描述旧主图规则，不能作为 union 主分析版提交。
