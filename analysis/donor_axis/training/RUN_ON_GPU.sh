#!/usr/bin/env bash
set -euo pipefail
pkg_dir="$(cd "$(dirname "$0")" && pwd)"
: "${LGA_DATA_DIR:?Set LGA_DATA_DIR to the directory containing dlpfc_*.h5ad}"
: "${LGA_OUTPUT_ROOT:?Set LGA_OUTPUT_ROOT to a new empty output directory}"
if [[ -e "$LGA_OUTPUT_ROOT" && -n "$(ls -A "$LGA_OUTPUT_ROOT")" ]]; then
  echo "Output directory is not empty: $LGA_OUTPUT_ROOT" >&2
  exit 2
fi
mkdir -p "$LGA_OUTPUT_ROOT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 "$pkg_dir/verify_h5ad_inputs.py" "$LGA_DATA_DIR" | tee "$LGA_OUTPUT_ROOT/input_check.log"
python3 "$pkg_dir/test_scoring_graph.py" | tee "$LGA_OUTPUT_ROOT/rule_check.log"
python3 "$pkg_dir/dualarm_union_fixed.py" --pair 151507,151508 --seed 42 --out "$LGA_OUTPUT_ROOT/smoke" | tee "$LGA_OUTPUT_ROOT/smoke.log"
python3 "$pkg_dir/dualarm_union_fixed.py" --out "$LGA_OUTPUT_ROOT/full" | tee "$LGA_OUTPUT_ROOT/full.log"
python3 "$pkg_dir/verify_output.py" "$LGA_OUTPUT_ROOT/full" | tee "$LGA_OUTPUT_ROOT/result_check.log"
(
  cd "$LGA_OUTPUT_ROOT"
  find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
)
tar -czf "${LGA_OUTPUT_ROOT%/}.tar.gz" -C "$(dirname "$LGA_OUTPUT_ROOT")" "$(basename "$LGA_OUTPUT_ROOT")"
sha256sum "${LGA_OUTPUT_ROOT%/}.tar.gz"
