#!/usr/bin/env bash
# Phase B (GPU server) command sequence for the WRR round-2 revision.
# See revision/README.md for what each step produces and which manuscript item it feeds.
#
# Usage:  edit the PLACEHOLDERS below, then run step by step, e.g.
#   bash run_revision.sh prepare
#   bash run_revision.sh main        # exp2 / exp3 / geo, hybrid + baseline, N seeds
#   bash run_revision.sh ablation
#   bash run_revision.sh sweep
#   bash run_revision.sh analysis
#   bash run_revision.sh timing
#   bash run_revision.sh all
# Every training step is resumable (finished runs are skipped).
set -euo pipefail

# ----------------------------------------------------------------- PLACEHOLDERS
GPU=0                                            # physical GPU id
DATA=/path/to/data                               # contains snotel_raw/<site>.zarr
META=/path/to/snotel_locations.csv               # columns paths, latitude, elevation
SITES=/path/to/site_list.csv                     # candidate sites (site_id|basins|site), e.g. metrics_snow17.csv
EXP3_CLUSTERS=/path/to/random_cluster_assignments.csv   # Exp 3 site -> cluster (column cluster|random_cluster)
CALIB_DIR=/path/to/standalone_snow_model/opt_params     # calibration.py output (<site>.csv), or set CALIB_CSV
CALIB_CSV=""                                     # alternative: site_id + 8 parameter columns
SNOW17_PRED_EXP2=/path/to/snow17_exp2_test_predictions.csv  # long: site_id,date,obs,pred (calibrated SNOW-17, Exp 1/2 test period)
GAPFILL_MASK=/path/to/swe_gapfill_mask.csv       # long: site_id,date,swe_gapfilled (1 = target was gap-filled)
OUT=/path/to/revision_outputs
N_SEEDS=3
PY=python
# -----------------------------------------------------------------------------

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
export CUDA_VISIBLE_DEVICES=$GPU
DEV=cuda:0            # = physical $GPU after CUDA_VISIBLE_DEVICES
# (A1's diff_snow17.py follows the input tensors' device; the pre-A1 version hard-coded cuda:7.)

PREP=$OUT/prep
SEEDS=$OUT/seeds
COMMON=(--data-path "$DATA" --metadata-csv "$META" --sites-csv "$PREP/sites_filtered.csv"
        --fold-csv-exp3 "$PREP/folds_exp3.csv" --fold-csv-geo "$PREP/folds_geo.csv"
        --device "$DEV" --n-seeds "$N_SEEDS" --extra "--skip-site-filter")

step_tests() {   # 0. A1 equivalence/unit tests (diff-SNOW-17 vs standalone) on the server env
  if [ -d "$REPO/tests" ]; then (cd "$REPO" && $PY -m pytest -q tests); else echo "no tests/ dir (A1 not merged?)"; fi
}

step_prepare() { # 1. fixed site cohort + shared fold tables (identical sites for all models)
  mkdir -p "$PREP"
  $PY "$HERE/prepare_sites.py" --data-path "$DATA" --metadata-csv "$META" --sites-csv "$SITES" \
      --exp3-groups-csv "$EXP3_CLUSTERS" --out-dir "$PREP" --split-seed 42 | tee "$PREP/prepare.log"
}

step_main() {    # 2-3. Exp 2, Exp 3 (Table 2 config for BOTH models) and S6 geographic, hybrid + baseline
  $PY "$HERE/run_seeds.py" --configs exp2_hybrid exp2_baseline exp3_hybrid exp3_baseline geo_hybrid geo_baseline \
      "${COMMON[@]}" --out-dir "$SEEDS" 2>&1 | tee -a "$OUT/main.log"
  # NB exp3 runs use 15 epochs / patience 5 (as the original Exp 3); geo uses 20 / 6 (SI S6).
}

step_ablation() { # 4. static-parameter and P+Tmean ablations (D3)
  $PY "$HERE/run_seeds.py" --configs exp2_static_seq exp2_static_site exp2_p_tmean \
      exp3_static_seq exp3_static_site exp3_p_tmean \
      "${COMMON[@]}" --out-dir "$SEEDS" 2>&1 | tee -a "$OUT/ablation.log"
}

step_sweep() {   # 5. hidden size {32,64,128}, validation only, 3 seeds
  $PY "$HERE/hidden_size_sweep.py" --experiments exp2 exp3 --models hybrid baseline \
      --hidden-sizes 32 64 128 --seeds 42 142 242 \
      --data-path "$DATA" --metadata-csv "$META" --sites-csv "$PREP/sites_filtered.csv" \
      --fold-csv-exp3 "$PREP/folds_exp3.csv" --device "$DEV" --extra "--skip-site-filter" \
      --out-dir "$OUT/sweep" 2>&1 | tee -a "$OUT/sweep.log"
}

step_analysis() { # 6. statistics, parameter diagnostics, gap-fill exclusion (seed 42 = primary run)
  A=$OUT/analysis; mkdir -p "$A"
  S=42
  E2H=$SEEDS/exp2_hybrid_seed$S/run_predictions_raw.csv.gz
  E2B=$SEEDS/exp2_baseline_seed$S/run_predictions_raw.csv.gz
  E3H=$SEEDS/exp3_hybrid_seed$S/all_predictions_raw.csv.gz
  E3B=$SEEDS/exp3_baseline_seed$S/all_predictions_raw.csv.gz
  GH=$SEEDS/geo_hybrid_seed$S/all_predictions_raw.csv.gz
  GB=$SEEDS/geo_baseline_seed$S/all_predictions_raw.csv.gz

  $PY "$HERE/paired_stats.py" --a "$E2H" --b "$E2B" --label-a Hybrid --label-b LSTM --out-dir "$A" --prefix exp2_hybrid_vs_lstm
  $PY "$HERE/paired_stats.py" --a "$E3H" --b "$E3B" --label-a Hybrid --label-b LSTM --out-dir "$A" --prefix exp3_hybrid_vs_lstm
  $PY "$HERE/paired_stats.py" --a "$GH"  --b "$GB"  --label-a Hybrid --label-b LSTM --out-dir "$A" --prefix geo_hybrid_vs_lstm
  if [ -f "$SNOW17_PRED_EXP2" ]; then
    $PY "$HERE/paired_stats.py" --a "$E2H" --b "$SNOW17_PRED_EXP2" --label-a Hybrid --label-b SNOW-17 \
        --out-dir "$A" --prefix exp2_hybrid_vs_snow17
  fi
  # static vs dynamic hybrid (ablation) on identical days
  $PY "$HERE/paired_stats.py" --a "$E2H" --b "$SEEDS/exp2_static_seq_seed$S/run_predictions_raw.csv.gz" \
      --label-a Dynamic --label-b Static --out-dir "$A" --prefix exp2_dynamic_vs_static_seq
  $PY "$HERE/paired_stats.py" --a "$E3H" --b "$SEEDS/exp3_static_seq_seed$S/all_predictions_raw.csv.gz" \
      --label-a Dynamic --label-b Static --out-dir "$A" --prefix exp3_dynamic_vs_static_seq

  CAL=(); [ -n "$CALIB_CSV" ] && CAL+=(--calibrated-csv "$CALIB_CSV"); [ -d "$CALIB_DIR" ] && CAL+=(--calibrated-dir "$CALIB_DIR")
  $PY "$HERE/parameter_diagnostics.py" --pred "$E2H" "${CAL[@]}" --site-meta "$META" --out-dir "$A/params_exp2"
  $PY "$HERE/parameter_diagnostics.py" --pred "$E3H" "${CAL[@]}" --site-meta "$META" --out-dir "$A/params_exp3"

  if [ -f "$GAPFILL_MASK" ]; then
    $PY "$HERE/gapfill_exclusion.py" --pred Hybrid="$E2H" --pred LSTM="$E2B" --mask "$GAPFILL_MASK" --out-dir "$A/gapfill_exp2"
    $PY "$HERE/gapfill_exclusion.py" --pred Hybrid="$E3H" --pred LSTM="$E3B" --mask "$GAPFILL_MASK" --out-dir "$A/gapfill_exp3"
  fi
}

step_timing() {  # 7. timing protocol (run on an otherwise idle GPU)
  $PY "$HERE/timing_benchmark.py" --device "$DEV" --batch-size 256 --seq-length 365 --hidden-size 64 \
      --warmup 3 --reps 20 --train-step --out-json "$OUT/timing/timing_b256.json"
}

case "${1:-all}" in
  tests) step_tests ;;
  prepare) step_prepare ;;
  main) step_main ;;
  ablation) step_ablation ;;
  sweep) step_sweep ;;
  analysis) step_analysis ;;
  timing) step_timing ;;
  all) step_tests; step_prepare; step_main; step_ablation; step_sweep; step_analysis; step_timing ;;
  *) echo "unknown step $1"; exit 1 ;;
esac
