# Experiment configurations (as the code stands)

Read from the code on branch `revision-fixes`. Where the revision fixes changed
a value, the table gives the value the **published runs used** and the new value
is marked "now". Paths are relative to `models/`.

## 1. Configuration table

| | Hybrid temporal | Hybrid spatial | Baseline temporal regional | Baseline spatial clusters | Baseline individual | Standalone SNOW-17 calibration |
|---|---|---|---|---|---|---|
| Entry point | `hybrid_model/run_temporal_experiments.py` → `hybrid_train_eval_temporal.train_regional_model` (train/eval from `hybrid_train_eval_spatial.py`) | `hybrid_model/run_spatial_experiments.py` → `hybrid_train_eval_spatial.test_cluster_from_csv` (the `randomized_cluster_spatial_holdout` call is commented out) | `hybrid_model/baseline_temporal_regional.py` | `hybrid_model/baseline_spatial_clusters.py` | `hybrid_model/baseline_individual.py` | `standalone_snow_model/calibration.py` (+ `test_script.sh`, `testing_snow17.ipynb`) |
| Model | `ParameterLSTM` → differentiable SNOW-17 | same | `RegionalLSTM` | `ClusterRegionalLSTM` | `SiteLSTM` | SNOW-17 (numpy), 8 calibrated params |
| Hidden size | 64 | 64 | 64 | **128** | 64 | n/a |
| LSTM layers | 1 | 1 | 1 | 1 | 1 | n/a |
| Dropout | none | none | 0.0 (a Dropout layer with p=0 in the head) | **0.2** (in the head; LSTM dropout inactive with 1 layer) | 0.0 (passed explicitly; class default 0.2) | n/a |
| Head | `Linear(64→8)` on every time step | same | last step h_T ⊕ statics → `Linear(66→64)`–ReLU–Dropout–`Linear(64→15)`–**ReLU** | h_T ⊕ statics → `Linear(130→128)`–ReLU–Dropout(0.2)–`Linear(128→1)`–**ReLU** | h_T → `Linear(64→32)`–ReLU–Dropout–`Linear(32→1)`–**ReLU** | n/a |
| Static inputs | Published runs: none to the LSTM; SNOW-17 got lat/elev of the **first sample of each batch** for the whole batch. Now: per-sample raw lat/elev to SNOW-17, and with `USE_STATICS=True` (default) z-scored lat/elev (training-site mean/std) concatenated to every LSTM time step | same as temporal | raw (un-normalized) lat, elev concatenated at the head | **all zeros**: `metadata` is not passed to `TemporalSnotelDataset`, so lat = elev = 0.0 | none | lat, elev of the site (melt factor seasonality, p_atm) |
| Trainable params | 18,440 (now 18,952 with statics) | same | — | — | — | 8 |
| Batch size | 256 | 256 (commented alternative: 1024) | 256 | 256 | 256 | n/a |
| Optimizer / LR | Adam, 1e-3, no weight decay; grad-norm clip 1.0 | same | Adam 1e-3, **weight_decay 1e-4**, no clipping | Adam 1e-3, **wd 1e-4**, **ReduceLROnPlateau** (×0.5, patience 10), clip 1.0 | Adam 1e-3, **wd 1e-4**, **ReduceLROnPlateau**, clip 1.0 | SCE-UA (spotpy), 5000 reps, ngs=7, kstop=5, peps=0.1, pcento=0.01 |
| Max epochs | 15 | 15 (commented alternative: 50) | 15 | 15 | **50** | n/a |
| Early-stopping patience | 5 (min_delta 1e-6) | 5 (min_delta 1e-6) | 5 | 5 | **15** | n/a |
| seq_length | 365 | 365 | 365 | 365 | 365 | full series |
| stride | 5 | 5 | **2** | **1** | **1** | n/a |
| pred_length | 15 (last 15 days of window) | 15 | 15 | **1** | **1** | all days |
| Outputs | 8 SNOW-17 params per day (scf, uadj, mfmax, mfmin, tipm, plwhc, pxtemp1, pxtemp2; sigmoid-scaled to the calibration bounds); nmf = 0.15, mbase = 0 fixed; SWE from SNOW-17 | same | 15 normalized SWE values | 1 normalized SWE value | 1 normalized SWE value | SWE |
| Loss | MSE on **raw SWE (mm)**, last 15 days | same | MSE on **normalized** SWE | MSE normalized | MSE normalized | RMSE (calibration objective) |
| Split | per site, chronological 70/15/15 | sites: test = cluster 3; val = 20 % of training-cluster sites; **full record** of every site (`train_ratio=1.0`) | chronological 70/15/15 | test = held-out cluster, val = 20 % of other-cluster sites, full records | chronological 70/15/15 | `split_ratio=0.8` → cal 0–80 %, "val" 80–90 %, test 90–100 % (`calibration.py`); the notebook evaluates 80–100 % |
| Seeds | `torch.manual_seed` + `np.random.seed` (SEED = 442 for RUN_NUMBER 5); no CUDA seed / cudnn determinism; site list shuffled with seed 442 and `valid_basins[3:]` drops 3 sites | **no torch seed**; `np.random.seed(14)` only for the train/val site split | torch, numpy, CUDA seeds + `cudnn.deterministic`; 10 runs, seeds 42…942 | **no torch seed**; `np.random.seed(42)` for the val-site choice | **none** | none (SCE-UA is stochastic) |
| Device | `cuda:7` | `cuda:0` | `cuda` | `cuda:7` | `cuda:7` | CPU |
| Site list | `metrics_temporal_regional.csv` (`basins`), existing, non-AK, > 7 yr after `dropna` | `random_cluster_assignments.csv` (see §4); test sites are **not** filtered for existence / AK / length | `csv_spare/metrics_snow17.csv`, non-AK, ≥ 7 yr, TAVG outlier check | `cluster_assignments.csv` | `metrics_snow17.csv`, no filtering | per `test_script.sh` |

## 2. Overlapping prediction windows

* Windows are built with `reshape_sequences` / `reshape_data`: window *k* covers
  days `[k·stride, k·stride+365)` and its target is the last `pred_length`
  days. With `stride < pred_length` the same calendar day is a target in
  `ceil(pred_length/stride)` windows (interior days): **3×** for the hybrids
  (15/5), **7–8×** for the regional baseline (15/2), **1×** for the
  pred_length=1 baselines.
* `hybrid_train_eval_spatial.evaluate` concatenates the `(n_windows, 15)`
  arrays of obs, preds and dates (`dates` = the last 15 date values of each
  window). **Dates are duplicated and nothing consolidates them.** The returned
  loss is the mean of per-batch MSEs over all (duplicated) entries.
  * Hybrid temporal (`train_regional_model`) saves only `obs`, `preds`,
    `test_loss` to `*_results.npz`; the dates are discarded (`_`). They can only
    be recovered from the deterministic window order (sites in list order,
    windows in order, `shuffle=False`). The dates in that dataset are day-of-year
    only (no year).
  * Hybrid spatial saves `*_test_dates.pkl` (float32 ns timestamps of the 15
    target days per window), so a consolidation is possible afterwards.
  * Baseline temporal regional computes NSE/KGE/RMSE/bias directly on the
    flattened duplicated arrays (each interior day weighted ~7.5×).
* Duplicates are **not identical**: each window restarts SNOW-17 from zero
  states and the LSTM from a zero hidden state with a different 365-day
  context, so the 3 predictions of one date differ. No averaging / last-window
  selection exists anywhere in the tracked code (outside `revision/`).

## 3. State initialization and the start of val/test

* Every window is independent: SNOW-17 states (`w_i`, `w_q`, `deficit`, `ati`)
  start at 0 and the LSTM hidden state at 0. The first 350 days of each window
  act as spin-up; only the last 15 days enter the loss/metrics.
* Val and test windows are cut **inside** their own chronological split (no
  warm-up borrowed from the preceding period). So the first prediction is day
  index 350 of the split for pred_length = 15 (hybrids, regional baseline) and
  day index 364 for pred_length = 1 (spatial-cluster and individual
  baselines): the first 350/364 days of every val and test period are never
  evaluated. With 15 % splits of a ~20-year record (~3 years) this removes about
  one third of the test period.
* The standalone SNOW-17 is run continuously from zero states over the whole
  test period and evaluated on every day (including the first winter, whose
  initial SWE is wrong if the test period begins with snow on the ground).
  The evaluation days and period therefore differ from the LSTM/hybrid ones.
* All datasets call `dropna()` on the daily record, so "365-day" windows can
  span gaps of missing days (more than a calendar year), and SNOW-17 treats
  non-consecutive days as consecutive.

## 4. Clustering

* **No KMeans (or any clustering) code is tracked in this repo**, and no cluster
  CSV is tracked (`.gitignore` excludes `*.csv` and the directories
  `/k_means_results_plots`, `/random_grouping_for_spatial_holdouts*`,
  `/randomized_cluster_experiments*`).
* Hybrid spatial loads
  `../randomized_cluster_experiments_v0/random_cluster_cv_random_grouping_for_spatial_holdouts_2_20250919_075546/random_cluster_assignments.csv`
  (column `random_cluster`, renamed to `cluster`): by its name a **random
  grouping**, not KMeans.
* `test_cluster_from_csv` with `test_cluster=3` trains only on sites whose
  cluster is in **{0, 1}** (`isin([0, 1])`), i.e. cluster 2 is not used at all.
* Baseline spatial clusters loads `cluster_assignments.csv` (column `cluster`)
  from the working directory and trains on all non-test clusters, so baseline
  and hybrid may use **different groupings** and different training sets.
* `run_spatial_experiments.py` also reads `./csv_spare/clusters.csv` into
  `selected_sites` but never uses it.

## 5. Contradictions with the paper (Table 2: h = 64, 1 layer, no dropout, lr 1e-3, batch 256, seq 365, same architecture for baseline and hybrid)

1. **Architectures differ.** Hybrid: per-time-step linear head. Baselines:
   many-to-one, 2-layer MLP head with statics concatenated at the head, final
   ReLU, weight decay 1e-4; spatial/individual baselines also use
   ReduceLROnPlateau.
2. **Spatial-cluster baseline uses h = 128 and dropout 0.2.**
3. **Final ReLU on normalized SWE (all three baselines).** Targets are
   z-scored (`(SWE − mean)/std`), so the ReLU forces predicted SWE ≥ training
   mean SWE; the baselines cannot predict zero or low SWE. This handicaps the
   baselines and probably needs re-running.
4. **Spatial-cluster baseline statics are all zero** (metadata not passed);
   regional baseline statics are raw, un-normalized lat/elev.
5. Different stride / pred_length / epochs / patience across experiments
   (see table); individual baseline uses 50 epochs, patience 15.
6. Spatial hybrid: val/test sets used to be normalized with **their own** input
   mean/std rather than the training sites' (fixed now: `means/stds` from
   the training dataset are passed); training uses clusters {0,1} only; no torch
   seed.
7. Hybrid temporal (and `temporal_site_individual_training`): `get_julian_day`
   decoded the day-of-year stored by `TemporalRegionalDataset` /
   `TemporalSnotelDataset` as nanoseconds since 1970, so **every day was
   Jan 1** and the SNOW-17 melt factor had no seasonal cycle
   (mf ≈ mfmin + 0.011·(mfmax − mfmin)). Fixed now. For the spatial hybrid
   (ns timestamps stored as float32), ~3 % of days were off by one; fixed by
   rounding to the nearest day.
8. Hybrid SNOW-17 used the first sample's lat/elev for the whole shuffled
   batch (fixed now: per-sample) and had the "not ripe" liquid-water
   double-count bug (fixed).
9. `reshape_sequences` (hybrid temporal) and `reshape_data` (hybrid spatial)
   left an all-zero window (zero forcing, zero SWE, date 0) whenever
   `(n_days − 365)` was a multiple of the stride (fixed now).
10. Standalone calibration: split 80/10/10 vs 70/15/15 for the LSTMs;
    `calibration.py` as committed references `self.cal_date` etc., which are
    never defined (the assignments are commented out), so it cannot run
    unchanged; `src/utils.nse` divides by Σ(obs − mean(**sim**))² instead of
    mean(obs).
11. Standalone SNOW-17 differs from the hybrid's SNOW-17 (ripeness test
    `qw > …` instead of `qw + w_q > …`; stale liquid water after melt-out;
    linear vs sigmoid rain/snow partition); see `tests/README.md`.
12. Unverified: the p_atm formula expects elevation in metres; check the
    units of `elevation` in `snotel_locations.csv` (SNOTEL metadata is often
    in feet).
