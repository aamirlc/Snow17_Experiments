# Revision experiments and analyses (WRR 2025WR043178, round 2)

These are the server-ready scripts for Phase B of `snow17_hybrid_modeling/revision_plan.md`.
Everything is argparse-driven. Run `run_revision.sh` step by step after you fill in its
placeholders. Every script prints its full protocol with `--help`.

**Prerequisite: the A1 code fixes must be merged.** The training scripts import
`ParameterLSTM(input_size, hidden_size, output_size, static_size=0)` and
`SNOW17Diff.forward(..., lat, elevation, ...)` with per-sample `(batch,)` lat/elev from
`models/hybrid_model/src`. If the old `ParameterLSTM` is found, they stop with an error.
A1's `SNOW17Diff` is batched natively and is called directly. The old per-sample
version would be wrapped in `torch.vmap` (detected automatically). A1 also removed the
hard-coded `cuda:7` and fixed `get_julian_day`.

## Files

| File | Purpose | Reviewer item |
|---|---|---|
| `rev_common.py` | Shared code: seeding, site filters, model construction, hybrid/baseline forward step, training loop with early stopping, prediction export, metrics. Imports the repo's datasets, `ParameterLSTM`, `SNOW17Diff` and `RegionalLSTM`; nothing is copied. | 1, 6 |
| `swe_diagnostics.py` | Water-year diagnostics (peak magnitude/timing, melt-out duration at 1/5/10/15 mm), NSE/KGE/RMSE/bias, and averaging of duplicate dates from overlapping windows | 4 |
| `prepare_sites.py` | Writes the fixed site cohort (`sites_filtered.csv`) and the shared fold tables (`folds_geo.csv`, `folds_exp3.csv`) once | 2, 7 |
| `spatial_holdout.py` | Spatial-holdout core for Exp 3 (cluster folds) and S6 (geographic folds), for either model | 2 |
| `baseline_geographic_holdout.py` / `hybrid_geographic_holdout.py` | S6 folds with 20 epochs, patience 6 and the Table 2 config, on the same fold table | 2 |
| `temporal_regional.py` | Exp 2 core (70/15/15 chronological split), either model | 1, 3 |
| `static_param_ablation.py` | Ablation variants `static_seq` (LSTM output collapsed to one parameter set per sequence), `static_site` (MLP(lat, elev) giving one parameter set per site), and `p_tmean` (dynamic hybrid with P + Tmean only), for exp2/exp3/geo | 3 |
| `run_seeds.py` | Runs N seeds per configuration (resumable) and aggregates mean ± sd across seeds (CSV + LaTeX) | 6 |
| `hidden_size_sweep.py` | h ∈ {32, 64, 128}, scored on the validation set only (the test set is never built), RMSE in mm, several seeds | 6 |
| `paired_stats.py` | Wilcoxon signed-rank test, site-block (or hierarchical) bootstrap CI of the median paired difference, Hodges–Lehmann estimate, Holm correction. Reports n sites and n site-years. Writes a LaTeX table and a CSV. | 4 |
| `parameter_diagnostics.py` | Representative-site time series, effective melt factor, activity masks, bound saturation, correlations, comparison with calibrated parameters, regional/regime variability | 5 |
| `gapfill_exclusion.py` | Metrics recomputed with gap-filled target days excluded | minor |
| `timing_benchmark.py` | Documented timing protocol (hardware, B, T, dtype, warmup, reps, synchronize; measured total) | minor |
| `run_revision.sh` | Ordered Phase B commands | – |

Reviewer item numbers follow `review_round2.md`: 1 = implementation, 2 = geographic
baseline, 3 = attribution/ablation, 4 = statistics, 5 = parameters, 6 = hyperparameters
and seeds, 7 = archive.

## Steps, outputs, and where they go in the manuscript

| Step (`run_revision.sh …`) | Main outputs | Feeds |
|---|---|---|
| `tests` | A1 test results | Response to comment 1 (equivalence vs. standalone SNOW-17) |
| `prepare` | `prep/sites_filtered.csv`, `prep/folds_geo.csv`, `prep/folds_exp3.csv` | §2.1 cohort (734), §2.3.3 / SI S6 fold sizes (141/72/271/250); Zenodo archive |
| `main` | `seeds/<cfg>_seed<s>/…` for exp2/exp3/geo × hybrid/baseline; `seeds/seeds_summary.{csv,tex}` | Fig. 3 CDFs, Table 3 (Exp 3 regional medians), SI Table S5 (needs a baseline column now), Table S6, new SI seed table, §3 text |
| `ablation` | same layout for `*_static_seq`, `*_static_site`, `*_p_tmean` | New ablation table (main text §3/§4 or SI) and the softened/causal Discussion claim |
| `sweep` | `sweep/hidden_sweep_summary.{csv,tex}`, `hidden_sweep.png` | §4 hidden-size sentence (replace the 4615/4772/4691 numbers), SI table |
| `analysis` | `analysis/*_paired_stats.{csv,tex}`, `params_exp*/…`, `gapfill_exp*/…` | Figs 5/8 captions and text (p values, CIs), SI Tables S3/S4 (thresholds), SI parameter section (Fig. S8 replacement plus new figures), §2.1 gap-fill sentence |
| `timing` | `timing/timing_b256.json` | §4 computational cost sentence |

### Per-run output layout

Exp 2 runs write to `<out>/<run>/run_*`. Spatial runs write to `<out>/<run>/fold<k>_*`, plus
concatenated `all_*` files.

- `*_predictions_raw.csv.gz` has one row per (window, target day), with columns
  `site_id, date, window, obs, pred` in mm. Hybrid runs also have `scf, uadj, mfmax, mfmin,
  tipm, plwhc, pxtemp1, pxtemp2` (physical units, after the sigmoid), `precip` (mm/d)
  and `tavg` (°C).
- `*_predictions_daily.csv.gz` is the same table with duplicate days averaged
  (`n_windows`).
- `*_site_metrics.csv` holds per-site NSE, KGE, RMSE and bias.
- `*_summary.json` holds the config, seed, git commit/dirty flag, environment, best epoch,
  and pooled val/test metrics. `*_history.csv` holds the loss curves. `*_best.pth` holds
  the weights.
- `fold_assignment_used.csv` is a copy of the fold table each spatial run used.

## Assumptions and design decisions (please check)

1. **One shared training loop** (`rev_common.fit_and_evaluate`) for both models and all
   variants. The existing `train()/evaluate()` can't express the variants and are being
   edited concurrently. The numerical recipe is unchanged: sigmoid-scaled parameters,
   NMF = 0.15, MBASE = 0, dt = 24 h, MSE on the last 15 days of each 365-day window,
   gradient clipping at 1.0, Adam with lr 1e-3, batch 256, stride 5, early stopping on
   validation loss.
2. **Day of year**: computed by `day_of_year_from_batch`, which handles both datasets.
   The legacy `get_julian_day` treated `TemporalRegionalDataset`'s day-of-year values as
   ns timestamps, so **every day became Jan 1 in the original Exp 2 hybrid**. The SNOW-17
   seasonal melt-factor modulation was then frozen near its minimum. A1 fixed this in
   `utils.py` too. Mention it in the response, because the published Exp 2 hybrid ran
   with it.
3. **Statics**: lat/elev are z-scored with training-site statistics before entering the
   LSTM. Raw lat/elev go to SNOW-17 per sample. The LSTM with statics has 18,952 parameters
   at h = 64 (the manuscript states 18,440, which is the count without statics).
4. **Baseline**: `--baseline-arch mirror` (default) is the hybrid's own `ParameterLSTM`
   with 1 output (normalized SWE per step, loss on the last 15 days). That makes it an
   exact architectural control at the Table 2 config. `--baseline-arch regional` uses the
   published Exp 2 `RegionalLSTM` head, whose final **ReLU acts on z-scored SWE** and so
   cannot predict below mean SWE. It is replaced by Identity unless `--legacy-relu`.
   Baseline loss is MSE on z-scored SWE (as originally). Predictions are de-normalized and
   clipped at 0 mm. Weight decay defaults to 0 (Table 2). The published Exp 2 baseline
   used 1e-4 and stride 2.
5. **Spatial datasets**: `SnotelDataset(period='train', train_ratio=1.0)` uses all years,
   as in the original Exp 3 code. Val/test now use the training sites' normalization; the
   original computed separate stats per dataset. The val split is 20% of non-test sites
   with `--split-seed 42`. The original Exp 3 used seed 14 and, in
   `test_cluster_from_csv`, trained only on clusters {0, 1} (see below).
6. **Fold tables are independent of the training seed**, so seed spread reflects
   initialization and batch order only.
7. **Overlapping windows** (stride 5 < pred_length 15): every analysis averages the up to
   3 predictions per (site, date).
8. **Water-year diagnostics** (`swe_diagnostics.py`) follow manuscript §2.3.4. Melt-out is
   the first day **after the series' own peak** below the threshold, and duration error
   is (t_out − t_peak)_pred − (t_out − t_peak)_obs. Water years need ≥ 200 days and an
   observed peak ≥ 10 mm. Melt-outs that never happen within the water year are censored
   (NaN). The notebook code behind the current figures (`figures/testing_temporal_regional.ipynb`,
   cell 21) instead used the first day ≤ 1 mm **from Oct 1**, not after the peak, and took
   the mean over years. Its numbers will not match.
9. **Activity masks** (`parameter_diagnostics.py`): melt parameters count on simulated
   SWE > 1 mm. SCF counts on P > 0 and T ≤ 5 °C. PXTEMP counts on P > 0 and |T| ≤ 5 °C.
   UADJ counts on snow-on days with P > 6 mm. Regimes are DJF temperature terciles plus a
   low-snow class (median peak < 100 mm). Regions are the S6 state groups unless the
   metadata has a `region` column.
10. **Calibrated parameters**: `calibration.py` writes `opt_params/<site>.csv` in SpotSetup
    order (scf, mfmax, mfmin, uadj, tipm, plwhc, pxtemp1, pxtemp2), which
    `--calibrated-dir` reads. Note that `calibration.py` defaults to `--split_ratio 0.8`
    (80/10/10), not the 70/15/15 stated for Exp 1.
11. **Gap-fill mask** is not in the data as far as the code shows. It has to be produced
    from the raw (pre-fill) SNOTEL WTEQ as a long CSV `site_id,date,swe_gapfilled`.
12. **SNOW-17 predictions for paired tests** must be exported as a long CSV
    `site_id,date,obs,pred` for the same test period.

## Things that cannot be done from the repository

- **Exp 3 cluster assignment / KMeans code is not in the repo.** The analysis notebook
  reads `randomized_cluster_experiments_v0/random_cluster_cv_random_grouping_for_spatial_holdouts_2_20250919_075546/random_cluster_assignments.csv`
  (column `random_cluster`). The path suggests a **random** grouping, not KMeans on
  hydroclimatic features as the manuscript says. Locate the file and the code that made
  it, then pass it as `EXP3_CLUSTERS`.
- **The geographic S6 training script is not in the repo.** `hybrid_geographic_holdout.py`
  replaces it, so the S6 hybrid numbers will be regenerated.
- **`run_spatial_experiments.py` used `test_cluster_from_csv`**, which trains only on
  clusters {0, 1} (it excludes cluster 2 when testing cluster 3), uses 15 epochs and
  patience 5. The Exp 3 numbers may not come from a proper 3-cluster training set.
- **`run_temporal_experiments.py` drops the first 3 valid sites** (`valid_basins[3:]`).
  The revision runs use all filtered sites.
- `snotel_locations.csv`, site lists and data are not in the repo, so all paths are
  placeholders.

## Local testing

The analysis scripts (`paired_stats`, `gapfill_exclusion`, `parameter_diagnostics`) were
tested on synthetic data. The full training pipeline (all variants, both fold sources,
seeds, sweep, timing) was smoke-tested on CPU against a scratch copy of the A1 version of
`models/hybrid_model`. Only `load_forcing` was patched, to read pickles, because zarr is
not installed locally. `SNOW17_HYBRID_DIR` points the scripts at such a copy and is for
testing only. Same-seed runs reproduced identical losses.

## Optional fast path (opt-in; default behaviour is unchanged)

Every training script that uses `rev_common.add_common_args` accepts:

| flag | default | effect |
|---|---|---|
| `--snow-backend fused` | `torch` | SNOW-17 time loop in one compiled call per batch (CUDA kernel / OpenMP) with a hand-written adjoint instead of the PyTorch loop + autograd. Same equations, float64; agrees with the reference to ~1e-12 mm and ~1e-14 relative in the gradients (`tests/test_snow17_fused.py`). Compiled on first use with `nvcc` (`$SNOW17_NVCC`, `$CUDA_HOME/bin`, `PATH`, `/usr/local/cuda/bin`) or `g++` for CPU tensors; cached in `~/.cache/snow17_fused` (`$SNOW17_FUSED_CACHE`). |
| `--fast-loader cpu\|gpu` | `off` | Batched-indexing loader with the same batches in the same order as the `DataLoader` for the same seed (`tests/test_fast_loader.py`); `gpu` also preloads all windows to `--device` (about 10 kB per 365-day window, i.e. ~16 GB for 1.6 M windows -- use `cpu` if that does not fit). |
| `--torch-threads N` | torch default | `torch.set_num_threads(N)`. On a many-core shared node the default (one thread per core) makes the small CPU tensor operations of the data path 10-50x slower; 4-8 is a good value. |

The wrappers (`run_seeds.py`, `hidden_size_sweep.py`, `static_param_ablation.py`) pass these through
`--extra "--snow-backend fused --fast-loader gpu --torch-threads 8"`.

* `speed_benchmark.py` -- forward / backward / training-step / loader / epoch timings of both backends and
  all loaders on real windows (protocol in its docstring).
* `compare_backends.py` -- trains the same model with the same seed on the reference and on the fast path
  and reports the differences in the loss curve, weights and predictions.
* `timing_benchmark.py --snow-backend fused` times the fused loop with the published protocol.
