"""Differentiable SNOW-17 vs the standalone (numpy) SNOW-17 on synthetic forcing.

The differentiable model is run with ripe_condition="anderson" and
rain_snow="linear", which must implement exactly the same equations as the
(fixed) standalone model in models/standalone_snow_model/src/snow17.py: Anderson
ripeness test (qw + w_q), linear rain-snow ramp, and liquid water / heat deficit
cleared at melt-out. Full series (including re-accumulation after melt-out)
are compared, for fixed parameters and for a sweep of random parameter sets.
"""
import numpy as np
import pytest
import torch

from conftest import SNOW17Diff, dates_from, doy, run_diff, run_standalone

ATOL = 1e-9  # mm
MODEL = SNOW17Diff(ripe_condition="anderson", rain_snow="linear")


def _scenarios():
    rng = np.random.default_rng(1)
    s = {}
    n = 120
    s["cold_accumulation"] = (dates_from((2001, 11, 1), n),
                              rng.uniform(0, 10, n) * (rng.random(n) < 0.6),
                              rng.uniform(-15, -3, n))
    t = np.r_[rng.uniform(-12, -2, 60), np.linspace(2, 12, 60), np.full(40, 15.0)]
    p = np.r_[rng.uniform(0, 15, 60), np.zeros(100)]
    s["warm_melt"] = (dates_from((2002, 1, 1), 160), p, t)
    t = np.r_[rng.uniform(-10, -2, 40), rng.uniform(3, 6, 10), rng.uniform(-5, -1, 20)]
    p = np.r_[rng.uniform(0, 10, 40), rng.uniform(10, 30, 10), rng.uniform(0, 5, 20)]
    s["rain_on_snow"] = (dates_from((2002, 1, 10), 70), p, t)
    # cold snow builds a heat deficit; brief warm spells produce melt smaller
    # than the deficit -> the "not ripe" (refreeze) branch
    t = np.r_[np.full(20, -15.0), np.tile([1.5, -12.0, 2.0, -10.0], 10)]
    p = np.r_[np.full(20, 10.0), np.tile([0.0, 3.0, 0.0, 0.0], 10)]
    s["refreeze_heat_deficit"] = (dates_from((2002, 1, 1), 60), p, t)
    n = 200
    days = np.arange(n)
    t = 6 * np.sin(days / 9.0) - 2 + rng.normal(0, 2, n)
    p = rng.uniform(0, 12, n) * (rng.random(n) < 0.5)
    s["alternating"] = (dates_from((2002, 1, 1), n), p, t)
    return s


SCENARIOS = _scenarios()


@pytest.mark.parametrize("elev", [800.0, 3200.0])
@pytest.mark.parametrize("lat", [40.0, 53.9, 54.0, 60.0])
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_swe_matches_standalone(name, lat, elev):
    """Full series (SWE and outflow) identical, including re-accumulation after melt-out."""
    dates, p, t = SCENARIOS[name]
    swe_ref, out_ref = run_standalone(dates, p, t, lat=lat, elevation=elev)
    swe, out = run_diff(dates, p, t, lat=lat, elevation=elev, model=MODEL)
    np.testing.assert_allclose(swe, swe_ref, atol=ATOL, rtol=0)
    np.testing.assert_allclose(out, out_ref, atol=ATOL, rtol=0)
    assert swe_ref.max() > 50  # scenario actually builds a snowpack


def _random_params(rng):
    return dict(scf=rng.uniform(0.7, 1.6), mfmax=rng.uniform(0.6, 2.5), mfmin=rng.uniform(0.05, 0.59),
                uadj=rng.uniform(0.05, 0.20), tipm=rng.uniform(0.1, 1.0), plwhc=rng.uniform(0, 0.4),
                pxtemp1=rng.uniform(-3, 0), pxtemp2=rng.uniform(0, 3))


def test_random_parameter_sweep_matches_standalone():
    """>= 40 random parameter sets inside the calibration bounds x all scenarios x 2 elevations x
    lat < / >= 54: max abs difference < 1e-9 mm in SWE and outflow."""
    rng = np.random.default_rng(2024)
    n = 0
    worst = 0.0
    for k in range(48):
        params = _random_params(rng)
        elev = (700.0, 3000.0)[k % 2]
        lat = (38.0, 61.0)[(k // 2) % 2]
        for name, (dates, p, t) in SCENARIOS.items():
            swe_ref, out_ref = run_standalone(dates, p, t, lat=lat, elevation=elev, **params)
            swe, out = run_diff(dates, p, t, lat=lat, elevation=elev, model=MODEL, **params)
            worst = max(worst, np.abs(swe - swe_ref).max(), np.abs(out - out_ref).max())
            n += 1
    assert n >= 40 * len(SCENARIOS)
    assert worst < ATOL, worst


def test_scenarios_cover_the_branches():
    """The synthetic scenarios exercise melt-out, rain-on-snow and the refreeze branch."""
    d, p, t = SCENARIOS["warm_melt"]
    swe, _ = run_diff(d, p, t, model=MODEL)
    assert swe[-1] == 0 and swe.max() > 100
    d, p, t = SCENARIOS["rain_on_snow"]
    assert (p * np.clip((t - (-1.0)) / 3.0, 0, 1) > 6).any()  # rain > 0.25 * dt
    d, p, t = SCENARIOS["refreeze_heat_deficit"]
    swe, out = run_diff(d, p, t, model=MODEL)
    warm_dry = np.where((t > 0) & (p == 0))[0]
    assert len(warm_dry) > 0
    np.testing.assert_allclose(swe[warm_dry], swe[warm_dry - 1], atol=1e-10)
    assert np.all(out[warm_dry] == 0)


def test_standalone_clears_liquid_water_at_meltout():
    """After melt-out the standalone no longer releases phantom outflow or re-adds stale
    liquid water to the next snowfall (mass conserving, identical to the differentiable model)."""
    n_acc, n_warm, n_dry = 40, 50, 10
    t = np.r_[np.full(n_acc, -8.0), np.full(n_warm, 8.0), np.full(n_dry, 12.0), [-10.0]]
    p = np.r_[np.full(n_acc, 8.0), np.zeros(n_warm + n_dry), [10.0]]
    dates = dates_from((2002, 2, 1), len(p))
    swe_ref, out_ref = run_standalone(dates, p, t, plwhc=0.2)
    swe, out = run_diff(dates, p, t, plwhc=0.2, model=MODEL)
    dry = slice(n_acc + n_warm, n_acc + n_warm + n_dry)
    assert np.all(swe_ref[dry] == 0) and np.all(out_ref[dry] == 0)
    assert swe_ref[-1] == pytest.approx(10.0 * 1.1)
    np.testing.assert_allclose(swe_ref, swe, atol=ATOL, rtol=0)
    # water balance: precipitation (x scf) = outflow + final SWE
    assert (p * 1.1)[:n_acc].sum() + 11.0 == pytest.approx(out_ref.sum() + swe_ref[-1], abs=1e-6)


def test_standalone_uses_anderson_ripeness_test():
    """Rain falling on a pack that already holds liquid water must count w_q (Anderson form):
    the standalone must differ from the old `qw > ...` form on this case and match the diff model
    with ripe_condition='anderson' but not with 'standalone'."""
    t = np.r_[np.full(15, -3.0), np.full(10, 4.0)]
    p = np.r_[np.full(15, 12.0), np.full(10, 1.0)]
    dates = dates_from((2002, 1, 1), len(p))
    swe_ref, _ = run_standalone(dates, p, t, plwhc=0.3, mfmax=2.0, mfmin=0.5)
    swe_a, _ = run_diff(dates, p, t, plwhc=0.3, mfmax=2.0, mfmin=0.5, model=MODEL)
    swe_o, _ = run_diff(dates, p, t, plwhc=0.3, mfmax=2.0, mfmin=0.5,
                        model=SNOW17Diff(ripe_condition="standalone", rain_snow="linear"))
    np.testing.assert_allclose(swe_ref, swe_a, atol=ATOL, rtol=0)
    assert np.abs(swe_ref - swe_o).max() > 1e-6


def _load_standalone_module(rel, name):
    import importlib.util
    import os
    from conftest import REPO
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(REPO, "models", "standalone_snow_model", rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_calibration_parameter_order_matches_declaration():
    """spotpy passes parameters in SpotSetup declaration order; simulation() must unpack by name."""
    cal = _load_standalone_module("calibration.py", "standalone_calibration")
    dates, p, t = SCENARIOS["alternating"]
    setup = cal.SpotSetup((np.array(dates), p, t, np.zeros(len(p))), 40.0, 2500.0)
    assert setup.param_names() == ["scf", "mfmax", "mfmin", "uadj", "tipm", "plwhc", "pxtemp1", "pxtemp2"]
    x = [1.1, 1.2, 0.3, 0.1, 0.2, 0.05, -1.0, 2.0]  # declared order
    swe = setup.run(x, "cal")
    swe_ref, _ = run_standalone(setup.cal_date, setup.cal_pr, setup.cal_tair, lat=40.0, elevation=2500.0)
    np.testing.assert_allclose(swe, swe_ref, atol=1e-12, rtol=0)
    # bounds declared for each name
    arr = cal.get_parameters_array(setup)
    bounds = {str(n): (lo, hi) for n, lo, hi in zip(arr["name"], arr["minbound"], arr["maxbound"])}
    # (spotpy shrinks the bounds by 1e-5 internally)
    assert bounds["uadj"] == pytest.approx((0.05, 0.20), abs=1e-3)
    assert bounds["mfmax"] == pytest.approx((0.6, 2.5), abs=1e-3)
    assert bounds["mfmin"] == pytest.approx((0.05, 0.59), abs=1e-3)
    # 80/20 chronological split
    assert len(setup.cal_date) == int(0.8 * len(p)) and len(setup.test_date) == len(p) - len(setup.cal_date)


def test_nse_uses_observed_mean():
    nse = _load_standalone_module("src/utils.py", "standalone_utils").nse
    obs = np.array([1.0, 2.0, 3.0, 4.0])
    assert nse(obs, obs + 10.0) == pytest.approx(1 - 400.0 / 5.0)
    assert nse(obs, np.full(4, obs.mean())) == pytest.approx(0.0)


def test_batched_per_sample_lat_elev_equals_individual_runs():
    """A batch with a different latitude/elevation (and parameters) per sample gives
    exactly the per-sample results."""
    rng = np.random.default_rng(7)
    B, T = 4, 200
    lats = torch.tensor([35.0, 54.0, 60.0, 66.0], dtype=torch.float64)
    elevs = torch.tensor([0.0, 1500.0, 3000.0, 4000.0], dtype=torch.float64)
    jday = torch.tensor(((np.arange(T) + 40) % 365) + 1, dtype=torch.float64).expand(B, T)
    prec = torch.tensor(rng.uniform(0, 15, (B, T)) * (rng.random((B, T)) < 0.5))
    tair = torch.tensor(6 * np.sin(np.arange(T) / 15.0) - 1 + rng.normal(0, 3, (B, T)))
    params = {
        "scf": rng.uniform(0.7, 1.6, (B, T)), "uadj": rng.uniform(0.05, 0.2, (B, T)),
        "mfmax": rng.uniform(0.6, 2.5, (B, T)), "mfmin": rng.uniform(0.05, 0.59, (B, T)),
        "tipm": rng.uniform(0.1, 1.0, (B, T)), "plwhc": rng.uniform(0, 0.4, (B, T)),
        "pxtemp1": rng.uniform(-3, 0, (B, T)), "pxtemp2": rng.uniform(0, 3, (B, T)),
    }
    params = {k: torch.tensor(v) for k, v in params.items()}
    model = SNOW17Diff()  # default hybrid configuration

    def run(idx, lat, elev):
        g = (lambda v: v[idx]) if idx is not None else (lambda v: v)
        return model(g(jday), g(prec), g(tair), lat, elev, 24, g(params["scf"]), g(params["uadj"]),
                     0.0, g(params["mfmax"]), g(params["mfmin"]), g(params["tipm"]), 0.15,
                     g(params["plwhc"]), g(params["pxtemp1"]), g(params["pxtemp2"]),
                     return_outflow=True)

    swe_b, out_b = run(None, lats, elevs)
    assert swe_b.shape == (B, T)
    for b in range(B):
        swe_1, out_1 = run(b, float(lats[b]), float(elevs[b]))
        torch.testing.assert_close(swe_b[b], swe_1, atol=1e-10, rtol=0)
        torch.testing.assert_close(out_b[b], out_1, atol=1e-10, rtol=0)
    # lat / elev actually matter (otherwise the test would be vacuous)
    swe_same, _ = run(None, float(lats[0]), float(elevs[0]))
    assert (swe_same - swe_b).abs().max() > 1e-3


def test_scalar_lat_equals_repeated_tensor():
    dates, p, t = SCENARIOS["alternating"]
    P = np.stack([p, p])
    Tm = np.stack([t, t])
    a, _ = run_diff(doy(dates), P, Tm, lat=60.0, elevation=3000.0)
    b, _ = run_diff(doy(dates), P, Tm, lat=torch.tensor([60.0, 60.0]),
                    elevation=torch.tensor([3000.0, 3000.0]))
    np.testing.assert_array_equal(a, b)


def test_bad_lat_shape_raises():
    dates, p, t = SCENARIOS["cold_accumulation"]
    with pytest.raises(ValueError):
        run_diff(doy(dates), np.stack([p, p]), np.stack([t, t]), lat=torch.tensor([40.0, 41.0, 42.0]))


def test_gradients_flow_to_parameters():
    dates, p, t = SCENARIOS["warm_melt"]
    T = len(p)
    params = {k: torch.full((2, T), v, dtype=torch.float64, requires_grad=True)
              for k, v in dict(scf=1.1, uadj=0.1, mfmax=1.2, mfmin=0.3, tipm=0.2,
                               plwhc=0.05, pxtemp1=-1.0, pxtemp2=2.0).items()}
    swe = SNOW17Diff()(torch.tensor(doy(dates)).expand(2, T), torch.tensor(np.stack([p, p])),
                       torch.tensor(np.stack([t, t])), torch.tensor([40.0, 60.0]),
                       torch.tensor([1000.0, 3000.0]), 24, params["scf"], params["uadj"], 0.0,
                       params["mfmax"], params["mfmin"], params["tipm"], 0.15, params["plwhc"],
                       params["pxtemp1"], params["pxtemp2"])
    swe.sum().backward()
    for name in ("scf", "mfmax", "mfmin", "pxtemp1", "pxtemp2"):
        g = params[name].grad
        assert torch.isfinite(g).all(), name
        assert g.abs().sum() > 0, name
