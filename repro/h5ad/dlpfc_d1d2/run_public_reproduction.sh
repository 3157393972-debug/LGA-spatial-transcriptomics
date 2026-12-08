#!/usr/bin/env bash
# D1/D2 公开输入复现：public SCE -> 中间件 -> H5AD -> 与归档原件逐字段核对
# 依赖：R(SingleCellExperiment, Matrix, spatialLIBD) + Python(anndata, numpy, scipy)
# 内存：>= 16 GB（spot-level SCE 为 33538 x 47681，载入峰值约 6-10 GB）
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT=""; ORIG_DIR="${ORIG_DIR:-/root/autodl-tmp/j}"; MANIFEST="${MANIFEST:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --orig-dir) ORIG_DIR="$2"; shift 2 ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$OUT" ]] || { echo "用法: bash run_public_reproduction.sh --out <输出目录> [--orig-dir <归档H5AD目录>] [--manifest <paper1_input_manifest.json>]" >&2; exit 2; }
mkdir -p "$OUT"

echo "== 0) 内存闸门 =="
LIMIT_BYTES=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)
if [[ "$LIMIT_BYTES" == "max" ]]; then
  AVAIL_GB=$(awk '/MemAvailable/{printf "%d", $2/1024/1024}' /proc/meminfo)
else
  AVAIL_GB=$(( LIMIT_BYTES / 1024 / 1024 / 1024 ))
fi
echo "可用内存上限: ${AVAIL_GB} GB"
if (( AVAIL_GB < 16 )); then
  echo "内存不足 16 GB：载入 spot-level SCE 会被内核 SIGKILL（本实例实测 exit 137）。" >&2
  echo "换到 >=16 GB 内存的实例后重跑，其余步骤无需修改。" >&2
  exit 3
fi

echo "== 1) 公开 SCE -> 中间件 =="
mkdir -p "$OUT/intermediates"
Rscript "$HERE/code/public_sce_to_intermediates.R" public - "$OUT/intermediates" | tee "$OUT/step1_extract.log"

echo "== 2) 重建 H5AD =="
python3 "$HERE/code/dlpfc_mtx_to_h5ad.py" \
  --data-dir "$OUT/intermediates" \
  --sidecar "$HERE/code/dlpfc_feature_names.json" \
  --sce-gene-ids "$OUT/intermediates/sce_gene_ids.txt" \
  --out-dir "$OUT/h5ad" \
  --report "$OUT/build_report.json" | tee "$OUT/step2_build.log"

echo "== 3) 与归档原件逐字段核对 =="
if [[ -n "$MANIFEST" ]]; then
  python3 "$HERE/code/verify_rebuilt_h5ad.py" --orig-dir "$ORIG_DIR" --rebuilt-dir "$OUT/h5ad" \
    --manifest "$MANIFEST" --report "$OUT/verify_report.json" | tee "$OUT/step3_verify.log"
else
  python3 "$HERE/code/verify_rebuilt_h5ad.py" --orig-dir "$ORIG_DIR" --rebuilt-dir "$OUT/h5ad" \
    --report "$OUT/verify_report.json" | tee "$OUT/step3_verify.log"
fi

echo "== 完成：判读标准见 expected_outputs.json（spots/genes、nnz、总 UMI、SHA256）=="
