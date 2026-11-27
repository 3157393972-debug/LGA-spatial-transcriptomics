#!/usr/bin/env bash
# Frozen nine-pair graph comparison. Run in the verified scientific GPU environment.
set -euo pipefail
pkg_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$pkg_root/../../.." && pwd)"
: "${DATA_DIR:?Set DATA_DIR to 12 verified dlpfc_<ID>.h5ad files}"
: "${OUT_ROOT:?Set OUT_ROOT to a NEW empty result directory}"
if [ -e "$OUT_ROOT" ] && [ -n "$(ls -A "$OUT_ROOT")" ]; then
  echo "OUT_ROOT is nonempty; refusing to overwrite: $OUT_ROOT" >&2
  exit 2
fi
mkdir -p "$OUT_ROOT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -m unittest discover -s "$pkg_root/code" -p 'test_bundle.py' -v \
  2>&1 | tee "$OUT_ROOT/offline_tests.log"
python3 "$pkg_root/code/preflight_inputs.py" --data-dir "$DATA_DIR" \
  --manifest "$repo_root/data/paper1_input_manifest.json" \
  2>&1 | tee "$OUT_ROOT/preflight.log"
python3 "$pkg_root/code/paired_graph_rule_sensitivity.py" \
  --archive-dir "$repo_root/results/paired_graph_control/archived" \
  --data-dir "$DATA_DIR" --output "$OUT_ROOT/paired_full9" --preflight \
  > "$OUT_ROOT/paired_preflight.json"
python3 "$pkg_root/code/paired_graph_rule_sensitivity.py" \
  --archive-dir "$repo_root/results/paired_graph_control/archived" \
  --data-dir "$DATA_DIR" --output "$OUT_ROOT/paired_full9" \
  2>&1 | tee "$OUT_ROOT/paired_training.log"
python3 "$pkg_root/code/summarize_paired.py" "$OUT_ROOT/paired_full9" \
  2>&1 | tee "$OUT_ROOT/paired_summary.log"
pairs=(
  151507-151508 151508-151509 151509-151510
  151669-151670 151670-151671 151671-151672
  151673-151674 151674-151675 151675-151676
)
python3 "$pkg_root/code/independent_graph_rule_sensitivity.py" \
  --data-dir "$DATA_DIR" --output "$OUT_ROOT/independent_full9" \
  --pairs "${pairs[@]}" --seeds 42 123 456 --epochs 500 --k 10 \
  --completion min_change \
  2>&1 | tee "$OUT_ROOT/independent_training.log"
python3 "$pkg_root/code/summarize_independent.py" "$OUT_ROOT/independent_full9" \
  --expected-pairs 9 2>&1 | tee "$OUT_ROOT/independent_summary.log"
(cd "$OUT_ROOT" && find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt)
echo "COMPLETE: $OUT_ROOT"
