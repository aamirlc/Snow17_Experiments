"""Fused SNOW-17 backend (compiled time loop + hand-written adjoint) vs the PyTorch
reference loop (``SNOW17Diff(backend="torch")``, differentiated by autograd).

For every case we compare SWE, outflow and all four model states after every step, and
the gradients of a random linear functional of all of those outputs with respect to
every per-step parameter series (scf, uadj, mbase, mfmax, mfmin, tipm, nmf, plwhc,
pxtemp1, pxtemp2), the forcing (precipitation, air temperature, day of year) and the
elevation.

Stated tolerances
* float64: values  |fused - ref| <= 1e-9 mm (observed ~1e-12);
           gradients |fused - ref| <= 1e-9 * max|ref gradient| (observed ~1e-15).
* float32: values  |fused - ref| <= 5e-3 mm + 2e-4 * |ref|  (observed 7e-4 mm);
           gradients |fused - ref| <= 2e-4 * max|ref gradient|  (observed 7e-6).
  (single precision: both implementations carry ~1e-7 relative rounding error that is
  accumulated over the sequence; exp/pow/sin differ in the last bit between libraries.)

The tests run on the CPU build and, when a GPU and nvcc are available, on the CUDA build.
"""
import numpy as np
import pytest
import torch

from conftest import SNOW17Diff, doy
from test_snow17_equivalence import SCENARIOS

from src import snow17_fused as sf

DEVICES = [d for d in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) if sf.is_available(d)]
if not DEVICES:
    pytest.skip("no compiler available for the fused SNOW-17 backend", allow_module_level=True)

DTYPES = [torch.float64, torch.float32]
MODES = [("anderson", "sigmoid"), ("standalone", "linear"), ("anderson", "linear"), ("standalone", "sigmoid")]
PARAM_NAMES = ["scf", "uadj", "mbase", "mfmax", "mfmin", "tipm", "nmf", "plwhc", "pxtemp1", "pxtemp2"]
# sampling ranges: the training limits (rev_common.PARAM_LIMITS) plus ranges for mbase / nmf
LIMITS = {"scf": (0.7, 1.6), "uadj": (0.05, 0.2), "mbase": (-0.5, 1.0), "mfmax": (0.6, 2.5),
          "mfmin": (0.05, 0.59), "tipm": (0.1, 1.0), "nmf": (0.05, 0.3), "plwhc": (0.0, 0.4),
          "pxtemp1": (-3.0, -0.2), "pxtemp2": (0.2, 3.0)}
STATES = ["ati", "w_q", "w_i", "deficit"]

VAL_TOL = {torch.float64: (1e-9, 0.0), torch.float32: (5e-3, 2e-4)}   # (atol mm, rtol)
GRAD_TOL = {torch.float64: 1e-9, torch.float32: 2e-4}                 # relative to max|grad|


def climates(seed=0, T=365):
    """(name, doy (B, T), prec, tair) for several climate regimes, one row per sample."""
    rng = np.random.default_rng(seed)
    out = {}
    B = 6
    start = rng.integers(1, 366, (B, 1))
    d = ((start + np.arange(T)[None, :] - 1) % 365 + 1).astype(float)
    season = np.cos(2 * np.pi * (d - 15) / 365)             # +1 mid January
    wet = lambda p, scale: np.where(rng.random((B, T)) < p, rng.gamma(1.5, scale, (B, T)), 0.0)
    out["seasonal_mountain"] = (d, wet(0.35, 6.0), -2 - 9 * season + rng.normal(0, 4, (B, T)))
    out["cold_accumulation"] = (d, wet(0.6, 5.0), rng.uniform(-18, -2, (B, T)))
    out["warm_low_snow"] = (d, wet(0.3, 5.0), 7 - 6 * season + rng.normal(0, 3, (B, T)))
    out["maritime_rain_on_snow"] = (d, wet(0.6, 14.0), 0.5 - 3 * season + rng.normal(0, 2.5, (B, T)))
    t = np.where((np.arange(T)[None, :] // 4) % 2 == 0, 2.5, -11.0) + rng.normal(0, 1.0, (B, T))
    out["refreeze_alternating"] = (d, wet(0.4, 4.0), t)
    t = np.r_[rng.uniform(-12, -2, 150), np.linspace(1, 16, 215)][None, :] + rng.normal(0, 1.5, (B, T))
    p = np.c_[wet(0.7, 8.0)[:, :150], np.zeros((B, T - 150))]
    out["accumulate_then_melt"] = (d, p, t)
    out["dry"] = (d, np.zeros((B, T)), -2 - 9 * season)
    return out


CLIMATES = climates()


def from_scenarios():
    """The scenarios of test_snow17_equivalence, padded to a common length (one per row)."""
    n = max(len(p) for _, p, _ in SCENARIOS.values())
    d, p, t = [], [], []
    for dates, pp, tt in SCENARIOS.values():
        k = n - len(pp)
        d.append(np.r_[doy(dates), (doy(dates)[-1] + np.arange(1, k + 1) - 1) % 365 + 1])
        p.append(np.r_[pp, np.zeros(k)])
        t.append(np.r_[tt, np.full(k, 3.0)])
    return np.array(d), np.array(p), np.array(t)


CLIMATES["equivalence_scenarios"] = from_scenarios()


def make_inputs(clim, seed, dtype, device, params="random"):
    d, p, t = CLIMATES[clim] if isinstance(clim, str) else clim
    B, T = p.shape
    g = torch.Generator().manual_seed(seed)
    mk = lambda a: torch.as_tensor(np.asarray(a), dtype=dtype).to(device).requires_grad_()
    inp = {"time": mk(d), "prec": mk(p), "tair": mk(t)}
    for n in PARAM_NAMES:
        lo, hi = LIMITS[n]
        if params == "random":          # independent value for every sample and step
            v = torch.rand(B, T, generator=g, dtype=torch.float64)
        elif params == "smooth":        # slowly varying, like the LSTM output
            v = torch.sigmoid(torch.cumsum(0.15 * torch.randn(B, T, generator=g, dtype=torch.float64), 1))
        else:                           # constant per sample
            v = torch.rand(B, 1, generator=g, dtype=torch.float64).expand(B, T)
        inp[n] = (lo + (hi - lo) * v).to(dtype).to(device).requires_grad_()
    lat = torch.tensor([35.0, 44.5, 53.9, 54.0, 61.0, 47.0, 58.0, 40.0], dtype=dtype)[:B]
    if B > 8:
        lat = torch.full((B,), 45.0, dtype=dtype)
    inp["lat"] = lat.to(device)
    inp["elevation"] = (500 + 3000 * torch.rand(B, generator=g, dtype=torch.float64)).to(dtype).to(
        device).requires_grad_()
    return inp


def run(model, inp, dt=24):
    swe, outflow, st = model(inp["time"], inp["prec"], inp["tair"], inp["lat"], inp["elevation"], dt,
                             *[inp[n] for n in PARAM_NAMES], return_outflow=True, return_states=True)
    return {"swe": swe, "outflow": outflow, **st}


GRAD_WRT = ["time", "prec", "tair", "elevation"] + PARAM_NAMES


def grads(out, inp, seed=7, only=None):
    g = torch.Generator().manual_seed(seed)
    loss = 0.0
    for k in (only or out):
        w = torch.rand(out[k].shape, generator=g, dtype=torch.float64) + 0.1
        loss = loss + (out[k] * w.to(out[k])).sum()
    gs = torch.autograd.grad(loss, [inp[n] for n in GRAD_WRT], allow_unused=True)
    return {n: (torch.zeros_like(inp[n]) if v is None else v) for n, v in zip(GRAD_WRT, gs)}


def compare(inp, dtype, ripe, rs, dt=24, only=None, val_tol=None, grad_tol=None):
    ref = run(SNOW17Diff(ripe, rs, backend="torch", dtype=dtype), inp, dt)
    fus = run(SNOW17Diff(ripe, rs, backend="fused", dtype=dtype), inp, dt)
    atol, rtol = val_tol or VAL_TOL[dtype]
    for k in ref:
        assert fus[k].dtype == dtype and fus[k].shape == ref[k].shape
        err = (fus[k] - ref[k]).abs()
        assert bool((err <= atol + rtol * ref[k].abs()).all()), (k, float(err.max()))
    g_ref, g_fus = grads(ref, inp, only=only), grads(fus, inp, only=only)
    tol = grad_tol or GRAD_TOL[dtype]
    for n in GRAD_WRT:
        scale = float(g_ref[n].abs().max())
        err = float((g_fus[n] - g_ref[n]).abs().max())
        assert err <= tol * max(scale, 1e-6), (n, err, scale)
    return ref, g_ref


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=["f64", "f32"])
@pytest.mark.parametrize("clim", list(CLIMATES))
def test_values_and_gradients_match_reference(clim, dtype, device):
    """Default physics (anderson / sigmoid), random parameters at every step."""
    ref, g = compare(make_inputs(clim, 1, dtype, device), dtype, "anderson", "sigmoid")
    if clim in ("seasonal_mountain", "cold_accumulation", "accumulate_then_melt"):
        assert float(ref["swe"].detach().max()) > 100  # a real snowpack
        assert float(g["scf"].abs().max()) > 0 and float(g["mfmax"].abs().max()) > 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ripe,rs", MODES)
@pytest.mark.parametrize("params", ["smooth", "constant"])
def test_all_model_variants_float64(ripe, rs, params, device):
    for clim in ["seasonal_mountain", "maritime_rain_on_snow", "refreeze_alternating",
                 "equivalence_scenarios"]:
        compare(make_inputs(clim, 3, torch.float64, device, params), torch.float64, ripe, rs)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(5))
def test_random_parameter_sets_float64(seed, device):
    for clim in ["seasonal_mountain", "warm_low_snow", "accumulate_then_melt"]:
        compare(make_inputs(climates(seed + 10)[clim], seed, torch.float64, device), torch.float64,
                "anderson", "sigmoid")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dt", [6, 24])
def test_other_time_step(dt, device):
    compare(make_inputs("seasonal_mountain", 2, torch.float64, device), torch.float64,
            "anderson", "sigmoid", dt=dt)


@pytest.mark.parametrize("device", DEVICES)
def test_the_scenarios_exercise_every_branch(device):
    """Guard against vacuous agreement: the climates hit all branches of the model."""
    seen = {k: 0 for k in ["melt_out", "ripe", "not_yet_ripe", "not_ripe", "ros", "ati_reset",
                           "deficit_capped", "new_snow_ati"]}
    for clim in CLIMATES:
        inp = make_inputs(clim, 1, torch.float64, device)
        o = {k: v.detach() for k, v in run(SNOW17Diff(backend="fused"), inp).items()}
        wi_prev = torch.cat([torch.zeros_like(o["w_i"][:, :1]), o["w_i"][:, :-1]], 1)
        seen["melt_out"] += int(((wi_prev > 0) & (o["w_i"] == 0)).sum())
        seen["ripe"] += int(((o["outflow"] > 0) & (o["w_i"] > 0)).sum())
        seen["not_yet_ripe"] += int(((o["outflow"] == 0) & (o["w_q"] > 0) & (o["deficit"] == 0)).sum())
        seen["not_ripe"] += int((o["deficit"] > 0).sum())
        seen["ati_reset"] += int(((o["ati"] == 0) & (o["w_i"] > 0)).sum())
        seen["deficit_capped"] += int(((o["deficit"] > 0) & (o["deficit"] >= 0.33 * o["w_i"] * (1 - 1e-12))).sum())
        fr = 1 - SNOW17Diff().snow_fraction(inp["tair"], inp["pxtemp1"], inp["pxtemp2"])
        seen["ros"] += int((((inp["prec"] * fr) > 6) & (wi_prev > 0)).sum())
        seen["new_snow_ati"] += int((inp["prec"] * (1 - fr) * inp["scf"] > 36).sum())
    assert all(v > 0 for v in seen.values()), seen


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ripe,rs", MODES)
def test_subgradients_at_branch_boundaries(ripe, rs, device):
    """Exact ties: tair == 0 (both temperature clamps), tair == mbase, tair == pxtemp
    (ends of the linear ramp), no snow (deficit == 0.33 * w_i == 0, the minimum() tie),
    melt == w_i exactly, lat == 54, and the day-of-year break points of the high-latitude
    melt-factor ramp. All numbers are exactly representable, so both implementations
    take the same side of every comparison and must use the same sub-gradient."""
    T = 24
    d = np.array([[77, 78, 79, 116, 117, 118, 227, 228, 229, 266, 267, 268] * 2,
                  [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] * 2,
                  [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111] * 2,
                  [78, 97, 116, 228, 247, 266, 77, 117, 227, 267, 150, 20] * 2], dtype=float)
    t = np.array([[0.0, -1.0, 0.0, 2.0, 0.0, -2.0, 1.0, 0.0, 0.0, 3.0, -1.0, 0.0] * 2,
                  [-2.0, -2.0, 0.0, 0.0, 1.0, 1.0, 0.0, -1.0, 2.0, 0.0, 0.0, 4.0] * 2,
                  [0.0] * T,
                  [-4.0, -4.0, 1.0, 1.0, 0.0, 2.0, -1.0, 3.0, 0.0, 0.0, 5.0, 5.0] * 2])
    p = np.array([[0.0, 8.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 16.0, 0.0, 2.0, 0.0] * 2,
                  [8.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0] * 2,
                  [0.0] * T,
                  [16.0, 0.0, 0.0, 32.0, 0.0, 0.0, 8.0, 0.0, 0.0, 64.0, 0.0, 0.0] * 2])
    inp = make_inputs((d, p, t), 0, torch.float64, device, params="constant")
    const = {"scf": 1.0, "uadj": 0.125, "mbase": 0.0, "mfmax": 1.0, "mfmin": 0.5, "tipm": 0.5,
             "nmf": 0.25, "plwhc": 0.25, "pxtemp1": -1.0, "pxtemp2": 1.0}
    for n, v in const.items():
        inp[n] = torch.full((4, T), v, dtype=torch.float64, device=device).requires_grad_()
    with torch.no_grad():
        inp["pxtemp2"][1, 4:6] = 1.0          # tair == pxtemp2
        inp["pxtemp1"][0, 1] = -1.0           # tair == pxtemp1
        inp["mbase"][3, 2:4] = 1.0            # tair == mbase
    inp["lat"] = torch.tensor([60.0, 54.0, 40.0, 70.0], dtype=torch.float64, device=device)
    compare(inp, torch.float64, ripe, rs, val_tol=(1e-12, 0.0), grad_tol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_exact_melt_out_tie(device):
    """melt == w_i exactly (8 mm of snow, then mf = 4 mm/degC/day * 2 degC with
    mfmax == mfmin so that the melt factor is exact): the reference takes the
    `melt >= w_i` branch; so must the fused loop."""
    T = 6
    d = np.full((1, T), 172.0)
    t = np.array([[-8.0, 2.0, 0.0, 0.0, 0.0, 0.0]])
    p = np.array([[8.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    inp = make_inputs((d, p, t), 0, torch.float64, device, params="constant")
    const = {"scf": 1.0, "uadj": 0.125, "mbase": 0.0, "mfmax": 1.0, "mfmin": 1.0, "tipm": 0.5,
             "nmf": 0.0, "plwhc": 0.25, "pxtemp1": -1.0, "pxtemp2": 1.0}
    for n, v in const.items():
        inp[n] = torch.full((1, T), v, dtype=torch.float64, device=device).requires_grad_()
    inp["lat"] = torch.tensor([40.0], dtype=torch.float64, device=device)
    ref, _ = compare(inp, torch.float64, "anderson", "linear", val_tol=(1e-12, 0.0), grad_tol=1e-12)
    assert float(ref["swe"][0, 0]) == 8.0 and float(ref["swe"][0, 1]) == 0.0
    with torch.no_grad():      # ... and it is a tie: marginally colder leaves snow
        inp["tair"][0, 1] = 2.0 - 1e-9
    assert 0 < float(run(SNOW17Diff("anderson", "linear", backend="fused"), inp)["swe"][0, 1]) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("only", [["swe"], ["outflow"], ["deficit", "ati"], ["w_q"], ["w_i"]])
def test_gradient_of_each_output_separately(only, device):
    for clim in ["seasonal_mountain", "refreeze_alternating"]:
        compare(make_inputs(clim, 4, torch.float64, device), torch.float64, "anderson", "sigmoid",
                only=only)


@pytest.mark.parametrize("device", DEVICES)
def test_training_style_loss_gradient(device):
    """MSE on the last 15 days through sigmoid-scaled parameters (the training loss)."""
    torch.manual_seed(0)
    d, p, t = CLIMATES["seasonal_mountain"]
    B, T = p.shape
    raw = torch.randn(B, T, 8, dtype=torch.float64).to(device).requires_grad_()
    obs = (torch.rand(B, 15, dtype=torch.float64) * 300).to(device)
    lims = [(0.7, 1.6), (0.05, 0.2), (0.6, 2.5), (0.05, 0.59), (0.1, 1.0), (0.0, 0.4), (-3.0, 0.0), (0.0, 3.0)]
    as_t = lambda a: torch.as_tensor(a, dtype=torch.float64).to(device)
    lat, elev = as_t([35.0, 44.5, 53.9, 54.0, 61.0, 47.0]), as_t([3000.0, 2500, 2000, 1500, 800, 2800])
    res = {}
    for be in ["torch", "fused"]:
        q = [torch.sigmoid(raw[..., i]) * (hi - lo) + lo for i, (lo, hi) in enumerate(lims)]
        swe = SNOW17Diff(backend=be)(as_t(d), as_t(p), as_t(t), lat, elev, 24, q[0], q[1], 0.0, q[2],
                                     q[3], q[4], 0.15, q[5], q[6], q[7])
        loss = torch.nn.functional.mse_loss(swe[:, -15:], obs)
        res[be] = (loss.item(), torch.autograd.grad(loss, raw)[0])
    assert abs(res["torch"][0] - res["fused"][0]) <= 1e-12 * abs(res["torch"][0])
    gr, gf = res["torch"][1], res["fused"][1]
    assert float(gr.abs().max()) > 0
    assert float((gr - gf).abs().max()) <= 1e-10 * float(gr.abs().max())


@pytest.mark.parametrize("device", DEVICES)
def test_shapes_scalars_and_broadcasting(device):
    """(seq,) inputs with float parameters, scalar lat/elev, and (a, b, seq) batches."""
    d, p, t = CLIMATES["seasonal_mountain"]
    as_t = lambda a: torch.as_tensor(a, dtype=torch.float64).to(device)
    args = (40.0, 2000.0, 24, 1.1, 0.1, 0.0, 1.2, 0.3, 0.2, 0.15, 0.05, -1.0, 2.0)
    a = SNOW17Diff(backend="torch")(as_t(d[0]), as_t(p[0]), as_t(t[0]), *args, return_outflow=True)
    b = SNOW17Diff(backend="fused")(as_t(d[0]), as_t(p[0]), as_t(t[0]), *args, return_outflow=True)
    assert b[0].shape == (p.shape[1],)
    for x, y in zip(a, b):
        assert float((x - y).abs().max()) <= 1e-9
    sh = (2, 3, p.shape[1])
    a = SNOW17Diff(backend="torch")(as_t(d).reshape(sh), as_t(p).reshape(sh), as_t(t).reshape(sh), *args)
    b = SNOW17Diff(backend="cuda")(as_t(d).reshape(sh), as_t(p).reshape(sh), as_t(t).reshape(sh), *args)
    assert b.shape == sh and float((a - b).abs().max()) <= 1e-9
    # float32 forcing is promoted to the model dtype exactly as in the reference
    b32 = SNOW17Diff(backend="fused")(as_t(d).float(), as_t(p).float(), as_t(t).float(), *args)
    a32 = SNOW17Diff(backend="torch")(as_t(d).float(), as_t(p).float(), as_t(t).float(), *args)
    assert b32.dtype == torch.float64 and float((a32 - b32).abs().max()) <= 1e-9
    with pytest.raises(ValueError):
        SNOW17Diff(backend="numpy")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ripe,rs", [("anderson", "sigmoid"), ("standalone", "linear")])
def test_gradcheck(ripe, rs, device):
    """torch.autograd.gradcheck (finite differences, float64) of the fused Function with
    respect to the packed per-step inputs and the atmospheric pressure, for SWE, outflow
    and the states. The day-of-year channel is held fixed (integer days)."""
    torch.manual_seed(0)
    B, T = 3, 14
    g = torch.Generator().manual_seed(5)
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(B, T, generator=g, dtype=torch.float64)
    time = torch.arange(60, 60 + T, dtype=torch.float64).expand(B, T)
    # cold snowy start, then alternating thaw / frost with some rain; magnitudes chosen so
    # that the +-1e-6 perturbations do not cross a branch
    tair = torch.cat([r(-9, -3)[:, :5], r(1.5, 6)[:, :3], r(-7, -2)[:, :2], r(2, 8)[:, :4]], 1)
    prec = torch.cat([r(5, 20)[:, :5], r(0, 12)[:, :3], r(1, 6)[:, :2], r(0, 30)[:, :4]], 1)
    cols = [time, prec, tair] + [r(*LIMITS[n]) for n in PARAM_NAMES]
    fixed = torch.stack(cols, -1).to(device)
    lat = torch.tensor([40.0, 60.0, 50.0], dtype=torch.float64, device=device)
    p_atm = torch.tensor([780.0, 850.0, 700.0], dtype=torch.float64, device=device, requires_grad=True)
    var = fixed[..., 1:].clone().requires_grad_()
    flags = (sf.FLAG_RIPE_STANDALONE if ripe == "standalone" else 0) | (
        sf.FLAG_RAIN_SNOW_LINEAR if rs == "linear" else 0)

    def f(v, pa):
        x = torch.cat([fixed[..., :1], v], -1)
        return sf.snow17_fused(x, lat, pa, 24, flags)

    assert torch.autograd.gradcheck(f, (var, p_atm), eps=1e-6, atol=1e-5, rtol=1e-4,
                                    nondet_tol=0.0, fast_mode=False)


@pytest.mark.parametrize("device", DEVICES)
def test_deterministic_and_no_double_backward(device):
    inp = make_inputs("seasonal_mountain", 1, torch.float64, device)
    m = SNOW17Diff(backend="fused")
    o1, o2 = run(m, inp), run(m, inp)
    g1, g2 = grads(o1, inp), grads(o2, inp)
    assert all(torch.equal(o1[k], o2[k]) for k in o1)
    assert all(torch.equal(g1[k], g2[k]) for k in g1)
    swe = run(m, inp)["swe"]
    (g,) = torch.autograd.grad(swe.sum(), inp["scf"], create_graph=True)
    with pytest.raises(RuntimeError):
        g.sum().backward()


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs CUDA build")
def test_cpu_and_cuda_builds_agree():
    a = run(SNOW17Diff(backend="fused"), make_inputs("seasonal_mountain", 1, torch.float64, "cpu"))
    b = run(SNOW17Diff(backend="fused"), make_inputs("seasonal_mountain", 1, torch.float64, "cuda"))
    for k in a:
        assert float((a[k] - b[k].cpu()).abs().max()) <= 1e-9
