"""Differentiable SNOW-17 vs the standalone (numpy) SNOW-17 on synthetic forcing.

The differentiable model is run with ripe_condition="standalone" and
rain_snow="linear" so that it implements exactly the same equations as
models/standalone_snow_model/src/snow17.py. The only remaining (intentional)
difference is that the differentiable model empties the liquid-water store when
the ice is gone, whereas the standalone keeps a stale w_q (see
test_standalone_keeps_stale_liquid_water). Sequences are therefore compared up
to the first complete melt-out when snow re-accumulates afterwards.
"""
import numpy as np
import pytest
import torch

from conftest import SNOW17Diff, dates_from, doy, run_diff, run_standalone

ATOL = 1e-8  # mm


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


def _first_meltout(swe):
    """Index of the first zero-SWE day after snow has been present (or len)."""
    started = np.cumsum(swe > 0) > 0
    idx = np.where(started & (swe == 0))[0]
    return idx[0] if len(idx) else len(swe)


@pytest.mark.parametrize("lat", [40.0, 60.0])
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_swe_matches_standalone(name, lat):
    dates, p, t = SCENARIOS[name]
    swe_ref, out_ref = run_standalone(dates, p, t, lat=lat, elevation=2500.0)
    swe, out = run_diff(dates, p, t, lat=lat, elevation=2500.0)

    k = _first_meltout(swe_ref)
    reaccumulates = k < len(swe_ref) and (swe_ref[k:] > 0).any()
    stop = k + 1 if reaccumulates else len(swe_ref)
    np.testing.assert_allclose(swe[:stop], swe_ref[:stop], atol=ATOL, rtol=0)
    # outflow identical up to and including the melt-out day
    np.testing.assert_allclose(out[:k + 1], out_ref[:k + 1], atol=ATOL, rtol=0)
    assert swe_ref.max() > 50  # scenario actually builds a snowpack


def test_scenarios_cover_the_branches():
    """The synthetic scenarios exercise melt-out, rain-on-snow and the refreeze branch."""
    d, p, t = SCENARIOS["warm_melt"]
    swe, _ = run_diff(d, p, t)
    assert swe[-1] == 0 and swe.max() > 100
    d, p, t = SCENARIOS["rain_on_snow"]
    assert (p * np.clip((t - (-1.0)) / 3.0, 0, 1) > 6).any()  # rain > 0.25 * dt
    # refreeze: on warm dry days during the deficit period melt refreezes, SWE unchanged
    d, p, t = SCENARIOS["refreeze_heat_deficit"]
    swe, out = run_diff(d, p, t)
    warm_dry = np.where((t > 0) & (p == 0))[0]
    assert len(warm_dry) > 0
    np.testing.assert_allclose(swe[warm_dry], swe[warm_dry - 1], atol=1e-10)
    assert np.all(out[warm_dry] == 0)


def test_full_series_with_reaccumulation_differs_only_by_stale_liquid_water():
    """Alternating case run in full: identical until the first melt-out; afterwards the
    standalone carries stale w_q. Patching the standalone to reset w_q at melt-out
    (a local copy, the repository file is untouched) makes the full series identical."""
    import importlib.util
    import pathlib
    import tempfile
    from conftest import STANDALONE_FILE, PARAMS, DT

    src = pathlib.Path(STANDALONE_FILE).read_text()
    patched = src.replace("            e = qw\n            swe = 0\n",
                          "            e = qw\n            swe = 0\n            w_q = 0.0\n            deficit = 0.0\n")
    assert patched != src
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "snow17_reset.py"
        path.write_text(patched)
        spec = importlib.util.spec_from_file_location("snow17_reset", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

    dates, p, t = SCENARIOS["alternating"]
    for lat in (40.0, 60.0):
        swe_ref, out_ref = mod.snow17(dates, p, t, lat=lat, elevation=2500.0, dt=DT, **PARAMS)
        swe, out = run_diff(dates, p, t, lat=lat, elevation=2500.0)
        np.testing.assert_allclose(swe, swe_ref, atol=ATOL, rtol=0)
        np.testing.assert_allclose(out, out_ref, atol=ATOL, rtol=0)


def test_standalone_keeps_stale_liquid_water():
    """Documented divergence: after melt-out the standalone keeps w_q, releases it as
    outflow again on every snow-free day, and adds it back to SWE on the next snowfall.
    The differentiable model empties the store (mass conserving)."""
    n_acc, n_warm, n_dry = 40, 50, 10
    t = np.r_[np.full(n_acc, -8.0), np.full(n_warm, 8.0), np.full(n_dry, 12.0), [-10.0]]
    p = np.r_[np.full(n_acc, 8.0), np.zeros(n_warm + n_dry), [10.0]]
    dates = dates_from((2002, 2, 1), len(p))
    swe_ref, out_ref = run_standalone(dates, p, t, plwhc=0.2)
    swe, out = run_diff(dates, p, t, plwhc=0.2)
    dry = slice(n_acc + n_warm, n_acc + n_warm + n_dry)
    assert np.all(swe_ref[dry] == 0) and np.all(swe[dry] == 0)
    assert np.all(out_ref[dry] > 0)          # standalone: water from nowhere
    assert np.all(out[dry] == 0)             # differentiable: nothing left to drain
    new_snow = 10.0 * 1.1
    assert swe[-1] == pytest.approx(new_snow)
    assert swe_ref[-1] > new_snow + 1.0      # phantom liquid water reappears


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
