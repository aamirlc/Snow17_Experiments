"""Smoke tests of the hybrid train/evaluate loop and data helpers (synthetic tensors)."""
import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import conftest  # noqa: F401  (sets sys.path)
from src.diff_snow17 import SNOW17Diff
from src.lstm import ParameterLSTM
from utils import compute_static_stats, get_julian_day, normalize_statics

LIMITS = {'scf': (0.7, 1.6), 'uadj': (0.05, 0.2), 'mfmax': (0.6, 2.5), 'mfmin': (0.05, 0.59),
          'tipm': (0.1, 1.0), 'plwhc': (0, 0.4), 'pxtemp1': (-3, 0), 'pxtemp2': (0, 3)}


def make_dataset(n=6, seq=60, pred=15, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, seq, 4, generator=g)
    y = torch.randn(n, pred, generator=g)
    stations = torch.arange(n)
    start = torch.randint(1, 300, (n, 1), generator=g)
    d = (((start + torch.arange(seq)) - 1) % 365 + 1).float().unsqueeze(-1)  # day of year
    prec = torch.rand(n, seq, generator=g) * 10
    tavg = -5 + 10 * torch.rand(n, seq, generator=g)
    oi = torch.stack([prec, tavg], dim=-1)
    oo = torch.rand(n, pred, generator=g) * 50
    lat = torch.tensor([38.0, 44.0, 47.0, 55.0, 60.0, 40.0])[:n]
    elev = torch.tensor([3000.0, 2000.0, 1500.0, 800.0, 500.0, 2600.0])[:n]
    statics = torch.stack([lat, elev], dim=-1)
    return TensorDataset(x, y, stations, d, oi, oo, statics)


@pytest.mark.parametrize("use_statics", [True, False])
def test_train_and_evaluate_run(use_statics):
    from hybrid_train_eval_spatial import evaluate, train
    torch.manual_seed(0)
    ds = make_dataset()
    stats = compute_static_stats(ds.tensors[-1]) if use_statics else None
    model = ParameterLSTM(4, 16, 8, static_size=2 if use_statics else 0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = [p.detach().clone() for p in model.parameters()]
    loss = train(model, opt, DataLoader(ds, batch_size=3, shuffle=True), SNOW17Diff(), LIMITS,
                 pred_length=15, device='cpu', use_statics=use_statics, static_stats=stats)
    assert np.isfinite(loss)
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    vloss, obs, preds, dates, params = evaluate(
        model, opt, DataLoader(ds, batch_size=4), SNOW17Diff(), LIMITS, pred_length=15,
        device='cpu', use_statics=use_statics, static_stats=stats)
    assert obs.shape == preds.shape == dates.shape == (6, 15)
    assert np.isfinite(vloss)


def test_evaluation_is_per_sample_independent_of_batch_composition():
    """Before the fix, lat/elev of the first sample in a batch were used for the whole
    batch, so a site's prediction depended on which batch it landed in."""
    from hybrid_train_eval_spatial import evaluate
    torch.manual_seed(0)
    ds = make_dataset()
    stats = compute_static_stats(ds.tensors[-1])
    model = ParameterLSTM(4, 16, 8, static_size=2)
    run = lambda bs: evaluate(model, None, DataLoader(ds, batch_size=bs), SNOW17Diff(), LIMITS,
                              pred_length=15, device='cpu', use_statics=True, static_stats=stats)[2]
    np.testing.assert_allclose(run(6), run(1), atol=1e-10)


def test_use_statics_requires_stats():
    from hybrid_train_eval_spatial import evaluate
    ds = make_dataset()
    model = ParameterLSTM(4, 8, 8, static_size=2)
    with pytest.raises(ValueError):
        evaluate(model, None, DataLoader(ds, batch_size=6), SNOW17Diff(), LIMITS,
                 pred_length=15, device='cpu', use_statics=True, static_stats=None)


def test_static_stats_use_unique_sites():
    statics = torch.tensor([[40.0, 1000.0]] * 10 + [[50.0, 3000.0]] * 2)
    stats = compute_static_stats(statics)
    torch.testing.assert_close(stats['mean'], torch.tensor([45.0, 2000.0]))
    torch.testing.assert_close(stats['std'], torch.tensor([5.0, 1000.0]))
    z = normalize_statics(statics, stats)
    torch.testing.assert_close(z[0], torch.tensor([-1.0, -1.0]))
    one_site = compute_static_stats(torch.tensor([[40.0, 1000.0]] * 3))
    torch.testing.assert_close(one_site['std'], torch.tensor([1.0, 1.0]))


def test_julian_day_from_day_of_year_passthrough():
    # TemporalSnotelDataset / TemporalRegionalDataset store day-of-year; these used to
    # be decoded as nanoseconds since 1970 -> every day became Jan 1 (doy 1)
    d = torch.tensor([[1.0, 32.0, 172.0, 366.0]])
    assert get_julian_day(d).tolist() == [[1, 32, 172, 366]]


def test_julian_day_from_float32_ns_timestamps():
    # SnotelDataset stores datetime64[ns] cast to float32 (~2 min resolution)
    dates = pd.date_range('1990-01-01', '2023-12-31', freq='D')
    ns = torch.tensor(dates.values.astype('datetime64[ns]').astype(np.int64).astype(np.float64))
    jd = get_julian_day(ns.float().unsqueeze(0))
    np.testing.assert_array_equal(jd.numpy()[0], dates.dayofyear.values)


def test_reshape_windows_have_no_zero_padding():
    from hybrid_train_eval_temporal import reshape_sequences
    from src.snotel_dataset import reshape_data
    L, stride, pred = 20, 5, 5
    n = L + 3 * stride  # (n - L) divisible by stride -> previously last window all zeros
    x = np.random.rand(n, 4) + 1
    y = np.random.rand(n) + 1
    out = reshape_sequences(x, y, L, np.arange(n) + 1.0, np.arange(n), x[:, :2], y, stride, pred)
    assert out[0].shape[0] == 4 and np.all(np.abs(out[0]).sum(axis=(1, 2)) > 0)
    np.testing.assert_array_equal(out[0][-1], x[n - L:])
    xd, yd, dd, io, wt = reshape_data(x, y[:, None], L, (np.arange(n) + 1.0)[:, None], x[:, :2],
                                      y[:, None], stride, pred)
    assert xd.shape[0] == 4 and np.all(np.abs(xd).sum(axis=(1, 2)) > 0)
    np.testing.assert_array_equal(yd[-1], y[n - pred:])
