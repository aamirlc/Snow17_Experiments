# Tests

Synthetic-forcing tests for the differentiable SNOW-17, `ParameterLSTM` and the
hybrid train/evaluate loop. They need no data files and no GPU.

## Running

```bash
python -m venv venv
venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
venv/bin/pip install numpy pandas pytest scikit-learn tqdm matplotlib xarray
cd Snow17_Experiments
../venv/bin/python -m pytest tests -q        # adjust the venv path as needed
```

`scikit-learn`, `tqdm`, `matplotlib` and `xarray` are only needed because the
training modules import them (`test_training_pipeline.py`).

## What is tested

* `test_snow17_equivalence.py`: `SNOW17Diff(ripe_condition="standalone", rain_snow="linear")`
  against `models/standalone_snow_model/src/snow17.py` with constant parameters
  expanded to `(batch, seq)` tensors, for cold accumulation, warm melt,
  rain-on-snow, refreeze/heat deficit (the "not ripe" branch) and alternating
  forcing, at 40°N and 60°N. SWE and outflow agree to 1e-8 mm.
  Also: a batch with a different lat/elev per sample equals the individual
  runs; gradients reach the parameters.
* `test_snow17_units.py`: accumulation, rain/snow partition, melt function
  (vs standalone, all days, both sides of 54°N), non-rain melt rate, heat
  deficit and refreeze (regression test for the old "not ripe" bug), liquid
  water retention, and mass balance (snow·scf + rain = ΔSWE + outflow).
* `test_parameter_lstm.py`: shapes with/without statics, parameter counts
  (18,440 without statics, 18,952 with 2 statics), and checks on the statics
  argument.
* `test_training_pipeline.py`: one train and one evaluate pass with and without
  statics. Also checks that a site's predictions don't depend on which batch it
  is in, plus `get_julian_day`, the static normalization stats and the
  window-building functions.

## Known, documented differences from the standalone SNOW-17

These are intentional in `SNOW17Diff` and are covered by tests:

1. **Ripeness test.** The default (`"anderson"`) is
   `qw + w_q > deficit·(1+plwhc) + w_qx`, as in Anderson (2006) and
   Hamman's code. The standalone was changed to `qw > …`, which lets liquid
   water build up above `plwhc·w_i` and delays outflow
   (`test_standalone_ripeness_variant_overfills_liquid_water`).
2. **Liquid water after melt-out.** `SNOW17Diff` empties `w_q` and `deficit`
   when the ice is gone. The standalone keeps the stale `w_q`, releases it
   again as outflow on every snow-free day and adds it back to SWE at the next
   snowfall (`test_standalone_keeps_stale_liquid_water`). With that reset
   patched into a temporary copy of the standalone, full series match
   (`test_full_series_with_reaccumulation_differs_only_by_stale_liquid_water`).
3. **Rain/snow partition.** The hybrid default is a sigmoid. `rain_snow="linear"`
   gives the standalone ramp.
4. **Shared mass leak.** Both codes lose `plwhc·deficit` when a cold pack
   ripens: the excess is computed with `deficit·(1+plwhc)` but only `deficit`
   refreezes (`test_known_plwhc_deficit_leak`).
