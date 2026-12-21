"""rev_common.FastBatchLoader vs torch DataLoader, and the opt-in fast training path
(fused SNOW-17 + fast loader) vs the reference path through rev_common.hybrid_step."""
import os
import sys
import types

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

import conftest  # noqa: F401  (sets sys.path for models/hybrid_model)

sys.path.insert(0, os.path.join(conftest.REPO, "revision"))
import rev_common as rc  # noqa: E402
from src import snow17_fused as sf  # noqa: E402


class Windows(Dataset):
    """Synthetic stand-in with the tensor attributes of SnotelDataset (ns timestamps in
    ``date_array``) or TemporalRegionalDataset (day of year in ``dates``)."""

    def __init__(self, n=53, seq=40, pred=15, kind="snotel", seed=0):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, seq, 4, generator=g)
        self.y = torch.randn(n, pred, generator=g)
        self.station_ids = torch.randint(0, 5, (n,), generator=g)
        start = torch.randint(3650, 18000, (n, 1), generator=g)          # days since 1970
        days = (start + torch.arange(seq)).numpy().astype("datetime64[D]")
        self.doy = (days - days.astype("datetime64[Y]").astype("datetime64[D]")).astype(np.int64) + 1
        if kind == "snotel":
            self.dates = None                                            # as in SnotelDataset
            ns = days.astype("datetime64[ns]").astype(np.int64)
            self.date_array = torch.from_numpy(ns.astype(np.float64)).float().unsqueeze(-1)
            self._d = self.date_array
        else:
            self.dates = torch.from_numpy(self.doy.astype(np.float32)).unsqueeze(-1)
            self._d = self.dates
        prec = torch.rand(n, seq, generator=g) * 12 * (torch.rand(n, seq, generator=g) < 0.5)
        tavg = -6 + 10 * torch.rand(n, seq, generator=g)
        self.in_org = torch.stack([prec, tavg], -1)
        self.wteq = torch.rand(n, pred, generator=g) * 80
        lat = 35 + 25 * torch.rand(n, generator=g)
        self.statics = torch.stack([lat, 500 + 2500 * torch.rand(n, generator=g)], -1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return (self.x[i], self.y[i], self.station_ids[i], self._d[i], self.in_org[i], self.wteq[i],
                self.statics[i])


def cfg(**kw):
    base = dict(device="cpu", batch_size=8, hidden_size=8, seed=3, deterministic=False)
    base.update(kw)
    return rc.RunConfig(**base)


@pytest.mark.parametrize("kind", ["snotel", "temporal"])
@pytest.mark.parametrize("shuffle", [True, False])
def test_same_batches_and_order_as_dataloader(kind, shuffle):
    ds = Windows(kind=kind)
    ref = rc.make_loader(ds, cfg(), shuffle)
    fast = rc.make_loader(ds, cfg(fast_loader="cpu"), shuffle)
    assert isinstance(fast, rc.FastBatchLoader) and len(fast) == len(ref)
    seen = []
    for _epoch in range(3):                       # the generator stream stays in step across epochs
        n = 0
        for a, b in zip(ref, fast, strict=True):
            n += 1
            for j in (0, 1, 2, 4, 5, 6):
                assert torch.equal(a[j], b[j])
            # the date tensor is replaced by the day of year the reference path derives from it
            assert torch.equal(rc.day_of_year_from_batch(a[3]), rc.day_of_year_from_batch(b[3]))
            seen.append(a[2].clone())
        assert n == len(ref)
    assert torch.equal(fast.tensors[3], torch.from_numpy(ds.doy.astype(np.float32)))
    if shuffle:
        assert not torch.equal(torch.cat(seen[:len(ref)]), torch.cat(seen[len(ref):2 * len(ref)]))


def test_fast_loader_tensors_are_shared_between_loaders():
    ds = Windows()
    a = rc.make_loader(ds, cfg(fast_loader="cpu"), True)
    b = rc.make_loader(ds, cfg(fast_loader="cpu"), False)
    assert all(x is y for x, y in zip(a.tensors, b.tensors))


@pytest.mark.skipif(not sf.is_available("cpu"), reason="no C++ compiler")
@pytest.mark.parametrize("param_mode", ["dynamic", "static_seq"])
def test_fast_path_training_matches_reference(param_mode):
    """Two epochs of rev_common.train_epoch: (torch SNOW-17 + DataLoader) vs
    (fused SNOW-17 + FastBatchLoader), same seed -> same losses and weights."""
    ds = Windows(n=40, seq=60)
    out = {}
    for name, kw in {"ref": {}, "fast": dict(snow_backend="fused", fast_loader="cpu")}.items():
        c = cfg(param_mode=param_mode, **kw)
        rc.set_seed(c.seed, deterministic=False)
        model = rc.build_model("hybrid", 4, c.hidden_size, True, param_mode)
        snow = rc.build_snow_model(c.snow_backend)
        assert snow.backend == ("fused" if name == "fast" else "torch")
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        loader = rc.make_loader(ds, c, shuffle=True)
        losses = [rc.train_epoch(model, snow, loader, opt, c) for _ in range(2)]
        df, vloss = rc.predict(model, snow, ds, c, [f"s{i}" for i in range(5)])
        out[name] = (losses, [p.detach().clone() for p in model.parameters()], df, vloss)
    (l0, w0, d0, v0), (l1, w1, d1, v1) = out["ref"], out["fast"]
    assert np.allclose(l0, l1, rtol=1e-6, atol=0) and np.isclose(v0, v1, rtol=1e-6)
    assert l0[1] != l0[0]
    for a, b in zip(w0, w1):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-5)
    assert (d0["date"].values == d1["date"].values).all()
    assert np.allclose(d0["pred"].values, d1["pred"].values, rtol=1e-5, atol=1e-4)


def test_default_config_is_the_reference_path():
    c = rc.RunConfig()
    assert c.snow_backend == "torch" and c.fast_loader == "off"
    assert rc.build_snow_model().backend == "torch"
    assert isinstance(rc.make_loader(Windows(), cfg(), True), torch.utils.data.DataLoader)
    import argparse
    ap = rc.add_common_args(argparse.ArgumentParser())
    a = ap.parse_args(["--model", "hybrid", "--data-path", "d", "--metadata-csv", "m",
                       "--sites-csv", "s", "--out-dir", "o"])
    c = rc.cfg_from_args(a)
    assert c.snow_backend == "torch" and c.fast_loader == "off"
