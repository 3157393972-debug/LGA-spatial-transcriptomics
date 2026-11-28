#!/usr/bin/env bash
# Rerun graph-dependent primary analyses using symmetrized union-kNN.
set -euo pipefail
PACKAGE="$(cd "$(dirname "$0")" && pwd)"
: "$DATA_DIR" "$MOUSE_DIR" "$OUTPUT_ROOT"
DATA_DIR="$(realpath "$DATA_DIR")"
MOUSE_DIR="$(realpath "$MOUSE_DIR")"
OUTPUT_ROOT="$(realpath -m "$OUTPUT_ROOT")"
if [ -e "$OUTPUT_ROOT" ] && [ -n "$(ls -A "$OUTPUT_ROOT")" ]; then
  echo "Output directory must be new and empty: $OUTPUT_ROOT" >&2
  exit 2
fi
mkdir -p "$OUTPUT_ROOT/logs"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -m unittest discover -s "$PACKAGE" -p 'test_stage_d.py' -v \
  2>&1 | tee "$OUTPUT_ROOT/logs/offline_tests.log"
python3 "$PACKAGE/verify_inputs.py" \
  --manifest "$PACKAGE/sources/data/paper1_input_manifest.json" \
  --data-dir "$DATA_DIR" --mouse-dir "$MOUSE_DIR" \
  2>&1 | tee "$OUTPUT_ROOT/logs/input_checks.log"
python3 "$PACKAGE/prepare_union_primary.py" \
  --sources "$PACKAGE/sources" --output "$OUTPUT_ROOT/stage" \
  2>&1 | tee "$OUTPUT_ROOT/logs/source_preparation.log"

STAGE="$OUTPUT_ROOT/stage"
export LGA_UNION_DATA_DIR="$DATA_DIR"
export LGA_UNION_PAIRED_OUT="$OUTPUT_ROOT/paired"
export LGA_UNION_LATENT_OUT="$OUTPUT_ROOT/s1b_latent"
export LGA_UNION_DIAG_OUT="$OUTPUT_ROOT/diagnostics"
export LGA_MOUSE_DATA_DIR="$MOUSE_DIR"
export LGA_MOUSE_OUT="$OUTPUT_ROOT/mouse"
mkdir -p "$LGA_UNION_PAIRED_OUT" "$LGA_UNION_LATENT_OUT" \
         "$LGA_UNION_DIAG_OUT" "$LGA_MOUSE_OUT" "$OUTPUT_ROOT/figure6"

run_step() {
  local name="$1"; shift
  echo "START $name"
  "$@" 2>&1 | tee "$OUTPUT_ROOT/logs/$name.log"
  echo "DONE $name"
}

run_step paired python3 "$STAGE/src/archive_original/unified_experiment.py"
test "$(find "$LGA_UNION_PAIRED_OUT" -maxdepth 1 -name 'donor*_unified.json' | wc -l)" -eq 3
run_step s1b_train python3 "$STAGE/src/archive_original/unified_experiment_d1_latent.py"
run_step s7_d2_latents python3 "$STAGE/src/archive_original/unified_experiment_d2_latent.py"
test "$(find "$LGA_UNION_LATENT_OUT/latent" -maxdepth 1 -name 'donor1_*_seed*.npz' | wc -l)" -eq 9
test "$(find "$LGA_UNION_LATENT_OUT/latent" -maxdepth 1 -name 'donor2_*_seed*.npz' | wc -l)" -eq 9
run_step s1b_numeric python3 "$STAGE/scripts/recompute_s1b_numeric.py" \
  "$LGA_UNION_LATENT_OUT/latent" "$OUTPUT_ROOT/s1b_group_count_relative.json"

export OUT="$OUTPUT_ROOT/independent"
export DATA_DIR
run_step independent bash "$STAGE/scripts/run_full_9pairs_3seeds.sh"
test "$(find "$OUT" -maxdepth 1 -name 'pair_*.json' | wc -l)" -eq 54
export BIB_FULL9_ROOT="$OUT"
export BIB_CANONICAL_OUT="$OUTPUT_ROOT/independent_canonical"
run_step independent_canonical python3 "$STAGE/src/current/recompute_canonical.py"
run_step independent_math python3 "$STAGE/src/current/verify_canonical_math.py"

run_step natural_mismatch python3 "$STAGE/src/historical/natural_mismatch_historical.py"
run_step encoder_sharing python3 "$STAGE/src/historical/encoder_sharing_historical.py"
run_step figure6_gcn python3 "$STAGE/scripts/run_figure6.py" \
  --data-dir "$DATA_DIR" --output-dir "$OUTPUT_ROOT/figure6" --method gcn-ae
run_step table1_graphsage python3 "$STAGE/analysis/table1/table1_graphsage_replay.py" \
  --archive-dir "$STAGE/archive_union" --data-dir "$DATA_DIR" \
  --input-manifest "$STAGE/data/paper1_input_manifest.json" \
  --output "$OUTPUT_ROOT/table1_graphsage"
test "$(find "$OUTPUT_ROOT/table1_graphsage" -maxdepth 1 -name '*_seed*.json' | wc -l)" -eq 15
run_step mouse python3 "$STAGE/src/current/mouse_full_target_recheck.py"

(
  cd "$OUTPUT_ROOT"
  find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
)
ARCHIVE="$(dirname "$OUTPUT_ROOT")/$(basename "$OUTPUT_ROOT").tar.gz"
tar -czf "$ARCHIVE" -C "$(dirname "$OUTPUT_ROOT")" "$(basename "$OUTPUT_ROOT")"
sha256sum "$ARCHIVE"
echo "COMPLETE: $ARCHIVE"
