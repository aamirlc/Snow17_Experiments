"""Process-level unit tests of the differentiable SNOW-17 (synthetic forcing)."""
import numpy as np
import pytest
import torch

from conftest import PARAMS, SNOW17Diff, dates_from, doy, run_diff, standalone

LINEAR = SNOW17Diff(ripe_condition="standalone", rain_snow="linear")
DEFAULT = SNOW17Diff()  # hybrid configuration: sigmoid partition, Anderson ripeness test


def test_cold_accumulation_is_scf_times_precip():
    n = 30
    p = np.linspace(0, 10, n)
    t = np.full(n, -10.0)
    swe, out = run_diff(np.full(n, 20.0), p, t, model=LINEAR, scf=1.3)
    np.testing.assert_allclose(swe, np.cumsum(1.3 * p), rtol=0, atol=1e-10)
    assert np.all(out == 0)


@pytest.mark.parametrize("t", [-5.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.9, 2.0, 5.0])
def test_linear_partition_matches_standalone_ramp(t):
    frac = LINEAR.snow_fraction(torch.tensor(t, dtype=torch.float64), torch.tensor(-1.0),
                                torch.tensor(2.0)).item()
    expected = 1.0 if t <= -1 else 0.0 if t >= 2 else np.interp(t, [-1, 2], [1, 0])
    assert frac == pytest.approx(expected, abs=1e-12)


def test_sigmoid_partition_properties():
    p1, p2 = torch.tensor(-1.0), torch.tensor(2.0)
    temps = torch.linspace(-10, 10, 201, dtype=torch.float64)
    frac = DEFAULT.snow_fraction(temps, p1, p2)
    assert torch.all(frac[1:] <= frac[:-1])                      # monotone decreasing
    assert DEFAULT.snow_fraction(torch.tensor(0.5), p1, p2).item() == pytest.approx(0.5)
    assert DEFAULT.snow_fraction(torch.tensor(-6.0), p1, p2).item() > 0.999
    assert DEFAULT.snow_fraction(torch.tensor(7.0), p1, p2).item() < 0.001
    # rain + snow = precipitation (snow before scf)
    _, out = run_diff(np.full(1, 100.0), [10.0], [0.5], model=DEFAULT, scf=1.0, plwhc=0.0)
    swe, _ = run_diff(np.full(1, 100.0), [10.0], [0.5], model=DEFAULT, scf=1.0, plwhc=0.0)
    assert swe[0] + out[0] == pytest.approx(10.0)


@pytest.mark.parametrize("lat", [30.0, 53.9, 54.0, 60.0, 70.0])
def test_melt_function_matches_standalone(lat):
    dates = dates_from((2003, 1, 1), 365) + dates_from((2004, 1, 1), 366)
    jd = torch.tensor(doy(dates))
    mf = SNOW17Diff.melt_function(jd, 24, lat, torch.tensor(1.4, dtype=torch.float64), torch.tensor(0.2, dtype=torch.float64)).numpy()
    ref = np.array([standalone.melt_function(d, 24, lat, 1.4, 0.2) for d in dates])
    np.testing.assert_allclose(mf, ref, atol=1e-12, rtol=0)


def test_melt_function_per_sample_latitude():
    jd = torch.tensor([[50.0, 97.0, 180.0, 250.0]] * 2)
    lat = torch.tensor([40.0, 60.0])
    mf = SNOW17Diff.melt_function(jd, 24, lat.unsqueeze(-1), torch.tensor(1.4, dtype=torch.float64), torch.tensor(0.2, dtype=torch.float64))
    for b in range(2):
        single = SNOW17Diff.melt_function(jd[b], 24, float(lat[b]), torch.tensor(1.4, dtype=torch.float64), torch.tensor(0.2, dtype=torch.float64))
        torch.testing.assert_close(mf[b], single)
    assert mf[1, 0] == pytest.approx(4 * 0.2)  # north of 54N, mid-Feb: av = 0 -> mfmin


def test_non_rain_melt_rate():
    """Isothermal (deficit-free) pack, no liquid-water capacity: daily SWE loss equals
    mf * (T - mbase) with mf from the melt function."""
    n_acc, n_melt = 10, 5
    t = np.r_[np.full(n_acc, 0.0), np.full(n_melt, 4.0)]   # snow at 0 C -> no heat deficit
    p = np.r_[np.full(n_acc, 20.0), np.zeros(n_melt)]
    jd = np.full(n_acc + n_melt, 172.0)
    swe, out = run_diff(jd, p, t, model=LINEAR, pxtemp1=0.5, pxtemp2=2.0, plwhc=0.0, scf=1.0,
                        nmf=0.0)
    mf = SNOW17Diff.melt_function(torch.tensor(172.0, dtype=torch.float64), 24, 40.0, torch.tensor(PARAMS["mfmax"], dtype=torch.float64),
                                  torch.tensor(PARAMS["mfmin"], dtype=torch.float64)).item()
    daily = mf * (4.0 - PARAMS["mbase"])
    np.testing.assert_allclose(-np.diff(swe[n_acc - 1:]), daily, rtol=1e-12)
    np.testing.assert_allclose(out[n_acc:], daily, rtol=1e-12)


def test_heat_deficit_refreezes_melt_without_creating_water():
    """Regression for the old 'not ripe' bug (w_q += qw and w_i += qw): melt smaller
    than the heat deficit refreezes; SWE must stay constant (no rain) and no outflow."""
    t = np.r_[np.full(15, -15.0), [1.0, 1.0, 1.0]]
    p = np.r_[np.full(15, 10.0), [0.0, 0.0, 0.0]]
    jd = np.full(len(p), 30.0)
    for model in (LINEAR, DEFAULT):
        swe, out = run_diff(jd, p, t, model=model)
        np.testing.assert_allclose(swe[15:], swe[14], atol=1e-6)
        assert np.all(out[15:] == 0)


def test_heat_deficit_delays_outflow():
    """A cold pack must satisfy its heat deficit before releasing water."""
    t_cold = np.r_[np.full(15, -15.0), np.full(10, 3.0)]
    t_warm = np.r_[np.full(15, 0.0), np.full(10, 3.0)]
    p = np.r_[np.full(15, 10.0), np.zeros(10)]
    jd = np.full(len(p), 120.0)
    kw = dict(model=LINEAR, pxtemp1=0.5, pxtemp2=2.0)
    _, out_cold = run_diff(jd, p, t_cold, **kw)
    _, out_warm = run_diff(jd, p, t_warm, **kw)
    first = lambda o: np.argmax(o > 0)
    assert out_warm[15:].sum() > out_cold[15:].sum()
    assert first(out_cold) > first(out_warm)


def test_liquid_water_retention():
    """Melt is first stored as liquid water up to plwhc * w_i; once the capacity is
    exceeded the excess drains and SWE = (1 + plwhc) * w_i."""
    plwhc = 0.1
    n_acc, n_melt = 10, 40
    t = np.r_[np.full(n_acc, 0.0), np.full(n_melt, 1.0)]  # snow at 0 C: no heat deficit
    p = np.r_[np.full(n_acc, 10.0), np.zeros(n_melt)]
    jd = np.full(n_acc + n_melt, 172.0)
    mf = SNOW17Diff.melt_function(torch.tensor(172.0, dtype=torch.float64), 24, 40.0, torch.tensor(PARAMS["mfmax"], dtype=torch.float64),
                                  torch.tensor(PARAMS["mfmin"], dtype=torch.float64)).item()
    melt = mf * 1.0
    w_i = 100.0 - melt * np.arange(1, n_melt + 1)
    alive = w_i > 0
    assert melt < plwhc * w_i[0]  # first day's melt fits in the liquid-water capacity

    for model in (LINEAR, SNOW17Diff("anderson", "linear")):
        swe, out = run_diff(jd, p, t, model=model, pxtemp1=0.5, pxtemp2=2.0, plwhc=plwhc,
                            scf=1.0, nmf=0.0)
        assert swe[n_acc] == pytest.approx(100.0) and out[n_acc] == 0  # retained, not drained
        assert (out[n_acc:][alive] > 0).any()                           # later it drains
        draining = alive & (out[n_acc:] > 0)
        np.testing.assert_allclose(swe[n_acc:][draining], (1 + plwhc) * w_i[draining], rtol=1e-12)

    # Anderson ripeness test (hybrid default): retained water never exceeds plwhc * w_i
    swe, _ = run_diff(jd, p, t, model=SNOW17Diff("anderson", "linear"), pxtemp1=0.5,
                      pxtemp2=2.0, plwhc=plwhc, scf=1.0, nmf=0.0)
    assert np.all(swe[n_acc:][alive] <= (1 + plwhc) * w_i[alive] + 1e-9)


def test_standalone_ripeness_variant_overfills_liquid_water():
    """Documents the ripeness-test difference: with the standalone test (qw > capacity
    instead of qw + w_q > capacity) liquid water keeps accumulating above plwhc * w_i
    while melt is small, delaying outflow."""
    plwhc = 0.05
    n_acc, n_melt = 20, 30
    t = np.r_[np.full(n_acc, 0.0), np.full(n_melt, 1.0)]
    p = np.r_[np.full(n_acc, 25.0), np.zeros(n_melt)]
    jd = np.full(n_acc + n_melt, 172.0)
    kw = dict(pxtemp1=0.5, pxtemp2=2.0, plwhc=plwhc, scf=1.0, nmf=0.0)
    swe_a, out_a = run_diff(jd, p, t, model=SNOW17Diff("anderson", "linear"), **kw)
    swe_s, out_s = run_diff(jd, p, t, model=SNOW17Diff("standalone", "linear"), **kw)
    assert out_a[n_acc:].sum() > 0
    assert out_s[n_acc:].sum() == 0          # standalone variant never drains here
    assert swe_s[-1] > swe_a[-1] + 50


def _mass_balance_residual(model, p, t, jd, **params):
    swe, out = run_diff(jd, p, t, model=model, **params)
    scf = params.get("scf", PARAMS["scf"])
    p1 = torch.full((len(p),), params.get("pxtemp1", PARAMS["pxtemp1"]), dtype=torch.float64)
    p2 = torch.full((len(p),), params.get("pxtemp2", PARAMS["pxtemp2"]), dtype=torch.float64)
    fs = model.snow_fraction(torch.tensor(t), p1, p2).numpy()
    inputs = p * fs * scf + p * (1 - fs)        # snow (gauge-corrected) + rain
    return np.cumsum(inputs) - (swe + np.cumsum(out))


@pytest.mark.parametrize("model", [LINEAR, DEFAULT], ids=["standalone-config", "hybrid-config"])
def test_mass_balance_without_liquid_capacity(model):
    """input precipitation (snow * scf + rain) = change in SWE + outflow, every day,
    for mixed cold/warm forcing with heat deficits, refreeze, rain-on-snow and melt-out."""
    rng = np.random.default_rng(3)
    n = 400
    t = 8 * np.sin(np.arange(n) / 20.0) - 1 + rng.normal(0, 3, n)
    p = rng.uniform(0, 20, n) * (rng.random(n) < 0.5)
    jd = (np.arange(n) % 365) + 1.0
    res = _mass_balance_residual(model, p, t, jd, plwhc=0.0)
    np.testing.assert_allclose(res, 0.0, atol=1e-8)


def test_mass_balance_isothermal_with_liquid_capacity():
    """With plwhc > 0 the balance is exact when there is no heat deficit."""
    rng = np.random.default_rng(4)
    n = 200
    t = np.abs(rng.normal(2, 3, n))          # never below 0 C -> no heat deficit
    p = rng.uniform(0, 20, n) * (rng.random(n) < 0.5)
    jd = (np.arange(n) % 365) + 1.0
    for model in (LINEAR, DEFAULT):
        res = _mass_balance_residual(model, p, t, jd, plwhc=0.2, pxtemp1=-1.0, pxtemp2=6.0)
        np.testing.assert_allclose(res, 0.0, atol=1e-8)


def test_known_plwhc_deficit_leak():
    """Inherited from the reference code: when a cold pack ripens, the excess is
    computed with deficit*(1+plwhc) but only `deficit` refreezes, so plwhc*deficit
    leaves the system. The leak is bounded by plwhc * max deficit (<= plwhc*0.33*w_i)."""
    t = np.r_[np.full(10, -15.0), [8.0]]
    p = np.r_[np.full(10, 10.0), [60.0]]
    jd = np.full(len(p), 100.0)
    res = _mass_balance_residual(LINEAR, p, t, jd, plwhc=0.2)
    leak = res[-1]
    assert leak > 0
    assert leak <= 0.2 * 0.33 * 110 + 1e-9
