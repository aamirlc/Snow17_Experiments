"""Shared utilities for the WRR round-2 revision experiments (Phase B, GPU server).

This module is imported by every *training* script in ``revision/``. It deliberately
re-uses the repository's own datasets, LSTM and differentiable SNOW-17 by importing
them from ``models/hybrid_model`` rather than copying them:

* ``src.lstm.ParameterLSTM``            -- LSTM -> per-time-step outputs (A1 interface:
                                           ``ParameterLSTM(input_size, hidden_size, output_size,
                                           static_size=0)``, ``forward(x, statics=None)``).
* ``src.diff_snow17.SNOW17Diff``         -- differentiable SNOW-17 (A1 interface: ``lat`` and
                                           ``elevation`` may be floats or ``(batch,)`` tensors).
* ``src.snotel_dataset.SnotelDataset``   -- spatial-holdout dataset (Exp 3 / geographic S6).
* ``hybrid_train_eval_temporal.TemporalRegionalDataset`` -- regional temporal dataset (Exp 2).
* ``baseline_temporal_regional.RegionalLSTM`` -- the published Exp 2 baseline head (optional).

The training/evaluation *loop* is re-implemented here (not imported) because the
revision variants (static-parameter ablation, forcing subsets, per-sample lat/elev,
seed control, validation-only scoring, per-site/per-date output with parameters)
cannot be expressed through the existing ``train()``/``evaluate()`` signatures, and
because those functions are being edited concurrently. The numerical recipe is the
same as ``hybrid_train_eval_spatial.train``: sigmoid-scaled parameters, NMF=0.15,
MBASE=0, dt=24 h, MSE on the last ``pred_length`` days of each 365-day window,
gradient clipping at 1.0, Adam.

Output format written by every training script (``<out>/<run>_*``):

* ``predictions_raw.csv.gz``  one row per (window, target day) -- duplicates exist when
  ``stride < pred_length`` (overlapping 15-day targets).
  Columns: site_id, date, window, obs, pred [, scf, uadj, mfmax, mfmin, tipm, plwhc,
  pxtemp1, pxtemp2, precip, tavg]  (hybrid only for the bracketed columns; parameters
  are in physical units, i.e. after the sigmoid scaling).
* ``predictions_daily.csv.gz`` the same, de-duplicated by averaging all windows that
  predict the same (site_id, date); column ``n_windows`` counts them.
* ``site_metrics.csv``  per-site NSE, KGE, RMSE (mm), bias (mm) from the daily file.
* ``summary.json`` config, seed, git commit, best epoch, val/test pooled metrics.
* ``history.csv``, ``best.pth``.
"""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from swe_diagnostics import series_metrics  # single definition of NSE/KGE/RMSE/bias

# --------------------------------------------------------------------------------------
# Paths / imports from the existing code base
# --------------------------------------------------------------------------------------
REVISION_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(REVISION_DIR)
# SNOW17_HYBRID_DIR overrides the model-code location (used only for local smoke tests).
HYBRID_DIR = os.environ.get("SNOW17_HYBRID_DIR", os.path.join(REPO_DIR, "models", "hybrid_model"))
if HYBRID_DIR not in sys.path:
    sys.path.insert(0, HYBRID_DIR)

PARAM_NAMES = ["scf", "uadj", "mfmax", "mfmin", "tipm", "plwhc", "pxtemp1", "pxtemp2"]
# Same limits as run_spatial_experiments.py / run_temporal_experiments.py (code values;
# note Table 1 lists PLWHC 0.005-0.40 whereas the code uses 0-0.4).
PARAM_LIMITS = {
    "scf": (0.7, 1.6),
    "uadj": (0.05, 0.2),
    "mfmax": (0.6, 2.5),
    "mfmin": (0.05, 0.59),
    "tipm": (0.1, 1.0),
    "plwhc": (0.0, 0.4),
    "pxtemp1": (-3.0, 0.0),
    "pxtemp2": (0.0, 3.0),
}
NMF = 0.15
MBASE = 0.0
DT_HOURS = 24

FORCING_SETS = {
    # columns of the dataset's ``x`` tensor: [PRCPSA, TMAX, TMIN, TAVG]
    "all": [0, 1, 2, 3],
    "p_tmean": [0, 3],
}

# State-defined geographic folds of SI Section S6.
GEO_REGIONS = {
    0: ("Cascades", ["WA", "OR"]),
    1: ("Sierra Nevada & Great Basin", ["CA", "NV"]),
    2: ("Rocky Mountains", ["CO", "WY", "MT"]),
    3: ("Intermountain West", ["UT", "ID", "AZ", "NM", "SD"]),
}
GEO_EXPECTED_N = {0: 141, 1: 72, 2: 271, 3: 250}


def state_of(site_id: str) -> str:
    """'618_CO_SNTL' -> 'CO'."""
    parts = str(site_id).split("_")
    return parts[1].upper() if len(parts) >= 2 else ""


def geographic_region(site_id: str) -> Optional[int]:
    st = state_of(site_id)
    for k, (_, states) in GEO_REGIONS.items():
        if st in states:
            return k
    return None


# --------------------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------------------
def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed python, numpy and torch (CPU+CUDA); optionally force deterministic cuDNN."""
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    # required by torch.use_deterministic_algorithms for cuBLAS on CUDA >= 10.2
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:  # older torch
            pass


def seed_worker(worker_id: int) -> None:  # DataLoader worker_init_fn
    import torch

    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def make_generator(seed: int):
    import torch

    g = torch.Generator()
    g.manual_seed(seed)
    return g


def git_info() -> Dict[str, str]:
    def _run(cmd):
        try:
            return subprocess.check_output(cmd, cwd=REPO_DIR, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return "unknown"

    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": "yes" if _run(["git", "status", "--porcelain"]) not in ("", "unknown") else "no",
    }


def env_info() -> Dict[str, str]:
    import torch

    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "platform": platform.platform(),
        "cuda_available": str(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        info["cuda"] = str(torch.version.cuda)
        info["cudnn"] = str(torch.backends.cudnn.version())
        info["gpu"] = torch.cuda.get_device_name(torch.cuda.current_device())
    return info


# --------------------------------------------------------------------------------------
# Sites and metadata
# --------------------------------------------------------------------------------------
SITE_COLUMNS = ["site_id", "basins", "site", "paths", "basin"]


def read_site_list(path: str) -> List[str]:
    """Read a site list from a CSV with one of the columns in SITE_COLUMNS (or a txt file)."""
    if path.endswith(".txt"):
        with open(path) as f:
            return [l.strip() for l in f if l.strip()]
    df = pd.read_csv(path)
    for c in SITE_COLUMNS:
        if c in df.columns:
            return df[c].astype(str).tolist()
    raise ValueError(f"{path}: none of the columns {SITE_COLUMNS} found (have {list(df.columns)})")


def read_metadata(path: str) -> Dict[str, Dict[str, float]]:
    """snotel_locations.csv -> {site_id: {'latitude':..., 'elevation':...}} (as in run_*.py)."""
    df = pd.read_csv(path)
    key = next(c for c in ["paths", "site_id", "site"] if c in df.columns)
    return {
        str(r[key]): {"latitude": float(r["latitude"]), "elevation": float(r["elevation"])}
        for _, r in df.iterrows()
    }


def filter_sites(sites: Sequence[str], data_path: str, min_days: int = 365 * 7,
                 check_tavg: bool = True, metadata: Optional[dict] = None) -> List[str]:
    """Replicates the site filters of the existing run scripts: zarr exists, not Alaska,
    > 7 years of complete (dropna) records, |TAVG| <= 100, and metadata available."""
    import xarray as xr

    keep = []
    for s in sites:
        p = os.path.join(data_path, "snotel_raw", f"{s}.zarr")
        if not os.path.exists(p) or "AK" in s:
            continue
        if metadata is not None and s not in metadata:
            print(f"[filter] {s}: no metadata, skipped")
            continue
        try:
            df = xr.open_zarr(p).to_dataframe().dropna()
        except Exception as e:  # pragma: no cover
            print(f"[filter] {s}: {e}")
            continue
        if len(df) <= min_days:
            continue
        if check_tavg and ("TAVG" not in df or df["TAVG"].min() < -100 or df["TAVG"].max() > 100):
            continue
        keep.append(s)
    print(f"[filter] kept {len(keep)}/{len(sites)} sites")
    return keep


def statics_stats(sites: Sequence[str], metadata: dict) -> Dict[str, List[float]]:
    """Mean/std of (lat, elev) over *training* sites, used to normalise the static inputs."""
    arr = np.array([[metadata[s]["latitude"], metadata[s]["elevation"]] for s in sites], dtype=float)
    sd = arr.std(0)
    sd[sd == 0] = 1.0
    return {"mean": arr.mean(0).tolist(), "std": sd.tolist()}


# --------------------------------------------------------------------------------------
# Dates
# --------------------------------------------------------------------------------------
NS_PER_DAY = 86_400 * 10 ** 9


def window_dates(ds) -> np.ndarray:
    """Calendar dates (datetime64[D]) of every window, shape (n_windows, seq_length).

    * TemporalRegionalDataset stores ``full_dates`` (datetime64[ns]).
    * SnotelDataset stores ns timestamps as float32 in ``date_array`` (precision ~1 min),
      so we round to the nearest day.
    """
    if hasattr(ds, "full_dates"):
        return np.asarray(ds.full_dates).astype("datetime64[D]")
    d = ds.date_array.numpy()[..., 0].astype(np.float64)
    days = np.round(d / NS_PER_DAY).astype(np.int64)
    return days.astype("datetime64[D]")


def day_of_year_from_batch(d) -> "torch.Tensor":
    """Julian day (1..366) from the batch ``d`` tensor of either dataset, vectorised.

    TemporalRegionalDataset puts the day of year directly in ``d`` (values <= 366);
    SnotelDataset puts float ns timestamps. The legacy ``utils.get_julian_day`` assumes ns
    timestamps for both, which maps day-of-year inputs to Jan 1 -- we handle both here.
    """
    import torch

    x = d[..., 0] if d.dim() == 3 else d
    if float(x.max()) <= 366.5:
        return x.double()
    days = torch.round(x.double().cpu() / NS_PER_DAY).long().numpy()
    dt = days.astype("datetime64[D]")
    doy = (dt - dt.astype("datetime64[Y]").astype("datetime64[D]")).astype(np.int64) + 1
    return torch.from_numpy(doy.astype(np.float64)).to(d.device)


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
def _parameter_lstm_cls():
    import inspect
    from src.lstm import ParameterLSTM  # noqa: E402  (models/hybrid_model/src)

    sig = inspect.signature(ParameterLSTM.__init__)
    if "static_size" not in sig.parameters:
        raise RuntimeError(
            "models/hybrid_model/src/lstm.py does not implement the A1 interface "
            "ParameterLSTM(input_size, hidden_size, output_size, static_size=0). "
            "Merge the A1 code fixes (branch revision-fixes) before running revision scripts.")
    return ParameterLSTM


def build_model(model_kind: str, n_forcings: int, hidden_size: int, use_statics: bool,
                param_mode: str = "dynamic", pred_length: int = 15,
                baseline_arch: str = "mirror", legacy_relu: bool = False):
    """Construct the network.

    model_kind='hybrid':
        param_mode 'dynamic' / 'static_seq' -> ParameterLSTM(out=8) (static_seq collapses
        its output over time in ``hybrid_step``); 'static_site' -> StaticSiteParamNet
        (MLP on normalised lat/elev only, one constant parameter set per site).
    model_kind='baseline':
        baseline_arch 'mirror'   -> ParameterLSTM(out=1): identical LSTM/inputs/head as the
                                    hybrid's LSTM, predicting normalised SWE per time step
                                    (Table 2 config; strict architectural control).
        baseline_arch 'regional' -> RegionalLSTM from baseline_temporal_regional.py (published
                                    Exp 2 head: final hidden state ++ statics -> MLP -> 15
                                    outputs). Its final ReLU acts on z-scored SWE, which
                                    forbids predictions below the mean SWE; it is replaced by
                                    Identity unless ``legacy_relu``.
    """
    import torch.nn as nn

    static_size = 2 if use_statics else 0
    if model_kind == "hybrid":
        if param_mode == "static_site":
            return StaticSiteParamNet(hidden_size=hidden_size, output_size=len(PARAM_NAMES))
        P = _parameter_lstm_cls()
        return P(input_size=n_forcings, hidden_size=hidden_size, output_size=len(PARAM_NAMES),
                 static_size=static_size)
    if model_kind == "baseline":
        if baseline_arch == "mirror":
            P = _parameter_lstm_cls()
            return P(input_size=n_forcings, hidden_size=hidden_size, output_size=1,
                     static_size=static_size)
        from baseline_temporal_regional import RegionalLSTM  # noqa: E402

        m = RegionalLSTM(input_size=n_forcings, hidden_size=hidden_size, num_layers=1,
                         output_size=pred_length, dropout=0.0, static_size=2)
        if not legacy_relu:
            m.fc[-1] = nn.Identity()
        return m
    raise ValueError(model_kind)


def _static_site_net():
    import torch.nn as nn

    class StaticSiteParamNet(nn.Module):
        """Regional *time-invariant* parameterisation: MLP(lat, elev) -> 8 SNOW-17 params.

        One parameter set per site, independent of forcing and time (a learned
        regional parameter-transfer function; reviewer request 'regional neural
        parameterization that produces parameters fixed in time for each site')."""

        def __init__(self, hidden_size=64, output_size=8, static_size=2):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(static_size, hidden_size), nn.Tanh(),
                                     nn.Linear(hidden_size, hidden_size), nn.Tanh(),
                                     nn.Linear(hidden_size, output_size))

        def forward(self, x, statics=None):
            out = self.net(statics)  # (B, 8)
            return out.unsqueeze(1).expand(-1, x.shape[1], -1)

    return StaticSiteParamNet


def StaticSiteParamNet(*a, **k):  # lazy torch import
    return _static_site_net()(*a, **k)


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# --------------------------------------------------------------------------------------
# SNOW-17
# --------------------------------------------------------------------------------------
def build_snow_model(backend: str = "torch"):
    """Differentiable SNOW-17 with per-sample lat/elev.

    ``backend='torch'`` (default) is the PyTorch reference loop; ``backend='fused'`` is the
    opt-in compiled time loop with a hand-written adjoint (same equations, see
    ``models/hybrid_model/src/snow17_fused`` and ``tests/test_snow17_fused.py``).

    The A1 version of ``SNOW17Diff`` is natively batched (``(batch, seq)`` forcings and
    parameters, ``(batch,)`` lat/elev) and is called directly, as in the A1 run scripts.
    For the pre-A1 per-sample implementation we fall back to ``torch.vmap`` with
    in_dims=0 for lat/elev. Argument order of SNOW17Diff.forward:
    (time, prec, tair, lat, elevation, dt, scf, uadj, mbase, mfmax, mfmin, tipm, nmf,
     plwhc, pxtemp1, pxtemp2)
    """
    import inspect

    import torch
    from src.diff_snow17 import SNOW17Diff  # noqa: E402

    if backend != "torch":
        return SNOW17Diff(backend=backend)
    model = SNOW17Diff()
    if "return_outflow" in inspect.signature(model.forward).parameters:  # A1 batched version
        return model
    return torch.vmap(model.forward, in_dims=(0, 0, 0, 0, 0, None, 0, 0, None, 0, 0, 0, None, 0, 0, 0))


def scale_params(raw):
    """raw (B, T, 8) LSTM outputs -> dict of (B, T) physical parameters (sigmoid scaling)."""
    import torch

    out = {}
    for i, n in enumerate(PARAM_NAMES):
        lo, hi = PARAM_LIMITS[n]
        out[n] = torch.sigmoid(raw[..., i]) * (hi - lo) + lo
    return out


# --------------------------------------------------------------------------------------
# Forward steps
# --------------------------------------------------------------------------------------
@dataclass
class RunConfig:
    model_kind: str = "hybrid"          # hybrid | baseline
    param_mode: str = "dynamic"         # dynamic | static_seq | static_site
    collapse: str = "mean"              # mean | last   (static_seq only)
    forcings: str = "all"               # all | p_tmean
    use_statics: bool = True
    baseline_arch: str = "regional"     # regional (published Exp 2 RegionalLSTM) | mirror
    baseline_statics: str = "zscore"    # zscore (training-site stats, as in the hybrid) | raw (original, unscaled)
    legacy_relu: bool = False
    hidden_size: int = 64
    seq_length: int = 365
    stride: int = 5
    pred_length: int = 15
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.0
    epochs: int = 30
    patience: int = 5
    min_delta: float = 1e-6
    clip_grad: float = 1.0
    seed: int = 42
    deterministic: bool = True
    device: str = "cuda:0"
    num_workers: int = 0
    snow_backend: str = "torch"         # torch (reference) | fused (compiled loop, opt-in)
    fast_loader: str = "off"            # off (torch DataLoader) | cpu | gpu (batched indexing)
    skip_test: bool = False
    save_val_predictions: bool = False
    statics_mean: List[float] = field(default_factory=lambda: [0.0, 0.0])
    statics_std: List[float] = field(default_factory=lambda: [1.0, 1.0])
    wteq_mean: float = 0.0              # dataset output normalisation (baseline only)
    wteq_std: float = 1.0


def _norm_statics(statics, cfg: RunConfig):
    import torch

    mu = torch.tensor(cfg.statics_mean, dtype=statics.dtype, device=statics.device)
    sd = torch.tensor(cfg.statics_std, dtype=statics.dtype, device=statics.device)
    return (statics - mu) / sd


def _call_net(model, x, s, cfg: RunConfig):
    if cfg.model_kind == "hybrid" and cfg.param_mode == "static_site":
        return model(x, s)
    if cfg.model_kind == "baseline" and cfg.baseline_arch == "regional":
        return model(x, s)
    return model(x, s) if cfg.use_statics else model(x)


def hybrid_step(model, snow, batch, cfg: RunConfig, return_extra: bool = False):
    """One hybrid forward pass. Returns (loss, obs_mm, pred_mm[, params, forcing])."""
    import torch
    import torch.nn.functional as F

    x, _y, _st, d, oi, oo, statics = batch
    dev = cfg.device
    x = x[..., FORCING_SETS[cfg.forcings]].to(dev)
    statics = statics.to(dev)
    s = _norm_statics(statics, cfg)
    raw = _call_net(model, x, s, cfg)                       # (B, T, 8)
    if cfg.param_mode == "static_seq":
        agg = raw.mean(dim=1) if cfg.collapse == "mean" else raw[:, -1, :]
        raw = agg.unsqueeze(1).expand(-1, raw.shape[1], -1)
    p = scale_params(raw)
    p = {k: v.double() for k, v in p.items()}
    jday = day_of_year_from_batch(d.to(dev))
    oi = oi.to(dev).double()
    oo = oo.to(dev).double()
    lat = statics[:, 0].double()
    elev = statics[:, 1].double()
    swe = snow(jday, oi[:, :, 0], oi[:, :, 1], lat, elev, DT_HOURS,
               p["scf"], p["uadj"], MBASE, p["mfmax"], p["mfmin"], p["tipm"], NMF,
               p["plwhc"], p["pxtemp1"], p["pxtemp2"])
    pred = swe[:, -cfg.pred_length:]
    loss = F.mse_loss(pred, oo)
    if not return_extra:
        return loss, oo, pred
    params = torch.stack([p[n][:, -cfg.pred_length:] for n in PARAM_NAMES], dim=-1)
    forcing = oi[:, -cfg.pred_length:, :]                  # raw precip (mm), tavg (C)
    return loss, oo, pred, params, forcing


def baseline_step(model, snow, batch, cfg: RunConfig, return_extra: bool = False):
    """Baseline LSTM forward. Loss is MSE on z-scored SWE (as in the original baselines);
    returned obs/pred are in mm (pred clipped at 0 mm, as in the paper's analysis)."""
    import torch
    import torch.nn.functional as F

    x, y, _st, _d, _oi, oo, statics = batch
    dev = cfg.device
    x = x[..., FORCING_SETS[cfg.forcings]].to(dev)
    y = y.to(dev)
    statics = statics.to(dev)
    if cfg.baseline_arch == "regional" and cfg.baseline_statics == "raw":
        s = statics.to(x.dtype)                             # as in baseline_temporal_regional.py
    else:
        s = _norm_statics(statics, cfg)
    out = _call_net(model, x, s, cfg)
    if out.dim() == 3:                                      # mirror: (B, T, 1)
        out = out[:, -cfg.pred_length:, 0]
    loss = F.mse_loss(out, y)
    pred_mm = torch.clamp(out.detach().double() * cfg.wteq_std + cfg.wteq_mean, min=0.0)
    if not return_extra:
        return loss, oo.to(dev).double(), pred_mm
    return loss, oo.to(dev).double(), pred_mm, None, None


def step_fn(cfg: RunConfig):
    return hybrid_step if cfg.model_kind == "hybrid" else baseline_step


# --------------------------------------------------------------------------------------
# Train / evaluate
# --------------------------------------------------------------------------------------
class FastBatchLoader:
    """Drop-in replacement for ``DataLoader(ds, batch_size, shuffle, generator=g)`` on the
    in-memory window datasets (SnotelDataset / TemporalRegionalDataset).

    * A batch is built with one indexing operation per tensor instead of ``batch_size``
      ``__getitem__`` calls plus collation.
    * The day of year of every window is computed once here (with
      ``day_of_year_from_batch``, i.e. the same values) and yielded in place of the date
      tensor, which removes a GPU -> CPU -> GPU round trip per batch.
    * ``device`` (e.g. ``'cuda:0'``) optionally moves the whole dataset to that device up
      front (about 10 kB per 365-day window).

    The batch composition and order are identical to the DataLoader's for the same
    generator: the same torch samplers are used and, like ``DataLoader.__iter__``, one
    int64 is drawn from the generator at the start of every epoch
    (``tests/test_fast_loader.py`` checks this against the installed torch).
    """

    def __init__(self, ds, batch_size: int, shuffle: bool, generator=None, device=None):
        import torch
        from torch.utils.data import BatchSampler, RandomSampler, SequentialSampler

        self.device = None if device in (None, "cpu") else torch.device(device)
        # prepared tensors are cached on the dataset (train/val/predict loaders share them)
        cache = ds.__dict__.setdefault("_fast_loader_tensors", {})
        key = str(self.device)
        if key not in cache:
            # SnotelDataset: date_array (ns timestamps); TemporalRegionalDataset: dates (doy)
            d = ds.date_array if hasattr(ds, "date_array") else ds.dates
            doy = torch.empty(d.shape[:2], dtype=torch.float32)
            for i in range(0, len(d), 16384):
                doy[i:i + 16384] = day_of_year_from_batch(d[i:i + 16384]).float()
            tensors = [ds.x, ds.y, ds.station_ids, doy, ds.in_org, ds.wteq, ds.statics]
            if len({len(t) for t in tensors}) != 1 or len(doy) != len(ds):
                raise ValueError("dataset tensors have inconsistent lengths")
            if self.device is not None:
                tensors = [t.to(self.device) for t in tensors]
            cache[key] = tensors
        self.tensors = cache[key]
        self.generator = generator
        self.dataset = ds
        sampler = RandomSampler(ds, generator=generator) if shuffle else SequentialSampler(ds)
        self.batch_sampler = BatchSampler(sampler, batch_size, drop_last=False)

    def __len__(self):
        return len(self.batch_sampler)

    def __iter__(self):
        import torch

        if self.generator is not None:  # DataLoader draws its base seed here
            torch.empty((), dtype=torch.int64).random_(generator=self.generator)
        for idx in self.batch_sampler:
            idx = torch.as_tensor(idx, dtype=torch.long, device=self.device)
            yield tuple(t.index_select(0, idx) for t in self.tensors)


def make_loader(ds, cfg: RunConfig, shuffle: bool):
    from torch.utils.data import DataLoader

    if cfg.fast_loader != "off":
        if cfg.fast_loader not in ("cpu", "gpu"):
            raise ValueError("fast_loader must be off, cpu or gpu")
        return FastBatchLoader(ds, cfg.batch_size, shuffle, generator=make_generator(cfg.seed),
                               device=cfg.device if cfg.fast_loader == "gpu" else None)
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle, num_workers=cfg.num_workers,
                      worker_init_fn=seed_worker, generator=make_generator(cfg.seed),
                      drop_last=False)


def train_epoch(model, snow, loader, optimizer, cfg: RunConfig) -> float:
    import torch

    model.train()
    f = step_fn(cfg)
    tot, n = 0.0, 0
    for batch in loader:
        optimizer.zero_grad()
        loss, _, _ = f(model, snow, batch, cfg)
        loss.backward()
        if cfg.clip_grad and cfg.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.clip_grad)
        optimizer.step()
        tot += float(loss.item())
        n += 1
    return tot / max(n, 1)


def predict(model, snow, ds, cfg: RunConfig, sites: Sequence[str], with_params: bool = True):
    """Run the model over ``ds`` (no shuffling) and return a long DataFrame with one row
    per (window, target day): site_id, date, window, obs, pred [+ params, precip, tavg]."""
    import torch

    model.eval()
    loader = make_loader(ds, cfg, shuffle=False)
    f = step_fn(cfg)
    dates_all = window_dates(ds)[:, -cfg.pred_length:]
    station = ds.station_ids.numpy()
    rows_obs, rows_pred, rows_par, rows_frc = [], [], [], []
    losses = []
    with torch.no_grad():
        for batch in loader:
            loss, obs, pred, par, frc = f(model, snow, batch, cfg, return_extra=True)
            losses.append(float(loss.item()))
            rows_obs.append(obs.cpu().numpy())
            rows_pred.append(pred.cpu().numpy())
            if with_params and par is not None:
                rows_par.append(par.cpu().numpy())
                rows_frc.append(frc.cpu().numpy())
    obs = np.concatenate(rows_obs)
    pred = np.concatenate(rows_pred)
    n, L = obs.shape
    df = pd.DataFrame({
        "site_id": np.repeat(np.asarray(sites, dtype=object)[station], L),
        "date": dates_all.reshape(-1),
        "window": np.repeat(np.arange(n), L),
        "obs": obs.reshape(-1),
        "pred": pred.reshape(-1),
    })
    if rows_par:
        par = np.concatenate(rows_par).reshape(n * L, -1)
        frc = np.concatenate(rows_frc).reshape(n * L, -1)
        for i, nme in enumerate(PARAM_NAMES):
            df[nme] = par[:, i].astype(np.float32)
        df["precip"] = frc[:, 0].astype(np.float32)
        df["tavg"] = frc[:, 1].astype(np.float32)
    return df, float(np.mean(losses)) if losses else float("nan")


def dedupe_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Average all overlapping windows that predict the same (site_id, date).

    With stride < pred_length every day is the target of up to pred_length/stride windows
    (e.g. 3 for stride 5 / pred 15); each window has a different 365-day spin-up, so
    predictions differ slightly. We consolidate by the arithmetic mean (obs are identical
    across windows) and keep the count in ``n_windows``."""
    num = [c for c in df.columns if c not in ("site_id", "date", "window")]
    g = df.groupby(["site_id", "date"], sort=True)
    out = g[num].mean()
    out["n_windows"] = g.size()
    return out.reset_index()


def site_metrics(daily: pd.DataFrame, obs_col="obs", pred_col="pred") -> pd.DataFrame:
    rows = []
    for s, g in daily.groupby("site_id"):
        rows.append({"site_id": s, "n_days": len(g), **series_metrics(g[obs_col].values, g[pred_col].values)})
    return pd.DataFrame(rows)


def pooled_summary(daily: pd.DataFrame, sm: pd.DataFrame) -> Dict[str, float]:
    o, p = daily["obs"].values, daily["pred"].values
    return {
        "n_sites": int(sm.shape[0]),
        "n_days": int(len(daily)),
        "rmse_mm_pooled": float(np.sqrt(np.mean((o - p) ** 2))),
        "median_KGE": float(sm["KGE"].median()),
        "median_NSE": float(sm["NSE"].median()),
        "mean_KGE": float(sm["KGE"].mean()),
        "median_bias_mm": float(sm["bias"].median()),
        "median_site_RMSE_mm": float(sm["RMSE"].median()),
    }


def check_fused_backend(model, batch, cfg: RunConfig, pred_tol_mm: float = 1e-6,
                        grad_rel_tol: float = 1e-8) -> dict:
    """Per-run guard for the opt-in fused SNOW-17: push one batch through the fused and the
    PyTorch reference backends, compare SWE predictions and the gradients of the loss
    w.r.t. every network weight, and raise if they disagree. Leaves no gradients behind and
    draws no random numbers: the hybrid networks have no dropout, so train mode (needed for
    cuDNN LSTM backward) is deterministic; the batch is supplied by the caller."""
    import torch

    was_training = model.training
    model.train()
    out = {}
    for name in ("fused", "torch"):
        model.zero_grad(set_to_none=True)
        loss, _, pred = hybrid_step(model, build_snow_model(name), batch, cfg)
        loss.backward()
        g = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
        out[name] = (pred.detach(), g.detach(), float(loss.item()))
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    (pf, gf, lf), (pr, gr, lr_) = out["fused"], out["torch"]
    # ratio in python floats: the weights' gradients are float32, where a 1e-300 floor underflows
    # to 0 and an all-zero gradient (e.g. a snow-free batch) would give 0/0 = NaN
    gdiff, gscale = float((gf - gr).abs().max()), float(gr.abs().max())
    res = {"pred_max_abs_diff_mm": float((pf - pr).abs().max()),
           "grad_max_rel_diff": gdiff / gscale if gscale > 0 else (0.0 if gdiff == 0 else float("inf")),
           "loss_fused": lf, "loss_torch": lr_, "batch_size": int(pf.shape[0])}
    if not (res["pred_max_abs_diff_mm"] <= pred_tol_mm and res["grad_max_rel_diff"] <= grad_rel_tol):
        raise RuntimeError(f"fused SNOW-17 disagrees with the reference: {res}")
    return res


def fit_and_evaluate(train_ds, val_ds, test_ds, sites_train, sites_val, sites_test,
                     cfg: RunConfig, out_dir: str, run_name: str,
                     extra_summary: Optional[dict] = None) -> dict:
    """Train with early stopping on validation loss, reload best weights, score the
    validation set (always) and the test set (unless cfg.skip_test). Writes all outputs."""
    import torch

    os.makedirs(out_dir, exist_ok=True)
    prefix = os.path.join(out_dir, run_name)
    set_seed(cfg.seed, cfg.deterministic)
    n_forc = len(FORCING_SETS[cfg.forcings])
    model = build_model(cfg.model_kind, n_forc, cfg.hidden_size, cfg.use_statics, cfg.param_mode,
                        cfg.pred_length, cfg.baseline_arch, cfg.legacy_relu).to(cfg.device)
    snow = build_snow_model(cfg.snow_backend) if cfg.model_kind == "hybrid" else None
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    train_loader = make_loader(train_ds, cfg, shuffle=True)
    val_loader = make_loader(val_ds, cfg, shuffle=False)
    f = step_fn(cfg)

    print(f"[{run_name}] model={cfg.model_kind} params={count_params(model)} "
          f"train={len(train_ds)} val={len(val_ds)} test={0 if test_ds is None else len(test_ds)} windows")
    backend_check = None
    if cfg.model_kind == "hybrid" and cfg.snow_backend == "fused":
        backend_check = check_fused_backend(model, next(iter(make_loader(val_ds, cfg, shuffle=False))), cfg)
        print(f"[{run_name}] fused-vs-reference check passed: {backend_check}")
    hist, best, best_ep, bad = [], float("inf"), -1, 0
    if os.path.exists(prefix + "_best.pth"):                # never reload a previous attempt's weights
        os.remove(prefix + "_best.pth")
    t0 = time.time()
    for ep in range(cfg.epochs):
        tr = train_epoch(model, snow, train_loader, opt, cfg)
        model.eval()
        vl, nb = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                loss, _, _ = f(model, snow, batch, cfg)
                vl += float(loss.item())
                nb += 1
        vl /= max(nb, 1)
        if not (np.isfinite(tr) and np.isfinite(vl)):
            pd.DataFrame(hist).to_csv(prefix + "_history.csv", index=False)
            raise FloatingPointError(f"[{run_name}] non-finite loss at epoch {ep + 1}: train={tr} val={vl}")
        hist.append({"epoch": ep + 1, "train_loss": tr, "val_loss": vl, "elapsed_s": time.time() - t0})
        flag = ""
        if vl < best - cfg.min_delta:
            best, best_ep, bad = vl, ep, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "config": asdict(cfg)},
                       prefix + "_best.pth")
            flag = " *"
        else:
            bad += 1
        print(f"[{run_name}] epoch {ep + 1}/{cfg.epochs} train={tr:.5f} val={vl:.5f}{flag}")
        if bad >= cfg.patience:
            print(f"[{run_name}] early stop at epoch {ep + 1}")
            break
    pd.DataFrame(hist).to_csv(prefix + "_history.csv", index=False)

    ck = torch.load(prefix + "_best.pth", map_location=cfg.device)
    model.load_state_dict(ck["model_state_dict"])

    summary = {"run_name": run_name, "config": asdict(cfg), "git": git_info(), "env": env_info(),
               "n_trainable_params": count_params(model), "best_epoch": best_ep + 1,
               "best_val_loss": best, "epochs_run": len(hist),
               "n_sites_train": len(set(sites_train)), "n_sites_val": len(set(sites_val)),
               "n_sites_test": 0 if sites_test is None else len(set(sites_test)),
               "fused_backend_check": backend_check}
    if extra_summary:
        summary.update(extra_summary)

    # validation scoring (always; used for hyper-parameter selection)
    vdf, _ = predict(model, snow, val_ds, cfg, sites_val, with_params=False)
    vdaily = dedupe_daily(vdf)
    vsm = site_metrics(vdaily)
    summary["val"] = pooled_summary(vdaily, vsm)
    if cfg.save_val_predictions:
        vdaily.to_csv(prefix + "_val_predictions_daily.csv.gz", index=False)
        vsm.to_csv(prefix + "_val_site_metrics.csv", index=False)

    if test_ds is not None and not cfg.skip_test:
        tdf, tloss = predict(model, snow, test_ds, cfg, sites_test, with_params=True)
        tdf.to_csv(prefix + "_predictions_raw.csv.gz", index=False)
        tdaily = dedupe_daily(tdf)
        tdaily.to_csv(prefix + "_predictions_daily.csv.gz", index=False)
        tsm = site_metrics(tdaily)
        tsm.to_csv(prefix + "_site_metrics.csv", index=False)
        summary["test"] = pooled_summary(tdaily, tsm)
        summary["test"]["loss"] = tloss
    with open(prefix + "_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print(f"[{run_name}] val: {summary['val']}")
    if "test" in summary:
        print(f"[{run_name}] test: {summary['test']}")
    return summary


# --------------------------------------------------------------------------------------
# Common argparse options
# --------------------------------------------------------------------------------------
def add_common_args(ap):
    ap.add_argument("--model", choices=["hybrid", "baseline"], required=True)
    ap.add_argument("--data-path", required=True, help="directory containing snotel_raw/<site>.zarr")
    ap.add_argument("--metadata-csv", required=True, help="snotel_locations.csv (paths, latitude, elevation)")
    ap.add_argument("--sites-csv", required=True, help="site list (column site_id|basins|site|paths)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--skip-site-filter", action="store_true",
                    help="trust --sites-csv as final (skip >7yr/TAVG/exists filtering)")
    ap.add_argument("--param-mode", choices=["dynamic", "static_seq", "static_site"], default="dynamic")
    ap.add_argument("--collapse", choices=["mean", "last"], default="mean")
    ap.add_argument("--forcings", choices=list(FORCING_SETS), default="all")
    ap.add_argument("--no-statics", action="store_true", help="do NOT feed lat/elev to the LSTM")
    ap.add_argument("--baseline-arch", choices=["mirror", "regional"], default="regional",
                    help="regional = the published Exp 2 RegionalLSTM (final ReLU removed, as in "
                         "the runs behind the published numbers); mirror = ParameterLSTM(out=1)")
    ap.add_argument("--baseline-statics", choices=["raw", "zscore"], default="zscore",
                    help="lat/elev fed to the RegionalLSTM head: z-scored with training-site stats "
                         "(as in the hybrid; used for all revised results) or raw (original, unscaled)")
    ap.add_argument("--legacy-relu", action="store_true")
    ap.add_argument("--hidden-size", type=int, default=64)
    ap.add_argument("--seq-length", type=int, default=365)
    ap.add_argument("--stride", type=int, default=None,
                    help="window stride (default: per model, as originally run: hybrid 5, baseline 2)")
    ap.add_argument("--pred-length", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=None,
                    help="Adam weight decay (default: per model, as originally run: hybrid 0, baseline 1e-4)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--clip-grad", type=float, default=None,
                    help="gradient-norm clip (default: per model, as originally run: hybrid 1.0, baseline none)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--non-deterministic", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--torch-threads", type=int, default=0,
                    help="torch.set_num_threads(N) (0 = leave torch's default). On many-core "
                         "shared machines the default makes small CPU tensor ops very slow.")
    ap.add_argument("--snow-backend", choices=["torch", "fused"], default="torch",
                    help="SNOW-17 time loop: PyTorch reference (default) or the compiled fused "
                         "loop with hand-written adjoint (much faster; needs nvcc/g++ once)")
    ap.add_argument("--fast-loader", choices=["off", "cpu", "gpu"], default="off",
                    help="batched-indexing loader with the same batch order as the DataLoader; "
                         "'gpu' also preloads the windows to --device")
    ap.add_argument("--skip-test", action="store_true",
                    help="never touch the test set (use for hyper-parameter sweeps)")
    ap.add_argument("--save-val-predictions", action="store_true")
    return ap


MODEL_RECIPES = {
    "hybrid": {"stride": 5, "weight_decay": 0.0, "clip_grad": 1.0},
    "baseline": {"stride": 2, "weight_decay": 1e-4, "clip_grad": 0.0},
}


def cfg_from_args(args) -> RunConfig:
    if getattr(args, "torch_threads", 0) > 0:
        import torch

        torch.set_num_threads(args.torch_threads)
    # Model-specific defaults = the recipes the published models were trained with
    # (hybrid: run_temporal_experiments.py; baseline: baseline_temporal_regional.py).
    recipe = MODEL_RECIPES[args.model]
    for k, v in recipe.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    return RunConfig(
        model_kind=args.model, param_mode=args.param_mode, collapse=args.collapse,
        forcings=args.forcings, use_statics=not args.no_statics, baseline_arch=args.baseline_arch,
        baseline_statics=args.baseline_statics,
        legacy_relu=args.legacy_relu, hidden_size=args.hidden_size, seq_length=args.seq_length,
        stride=args.stride, pred_length=args.pred_length, batch_size=args.batch_size, lr=args.lr,
        weight_decay=args.weight_decay, epochs=args.epochs, patience=args.patience,
        clip_grad=args.clip_grad, seed=args.seed, deterministic=not args.non_deterministic,
        device=args.device, num_workers=args.num_workers, snow_backend=args.snow_backend,
        fast_loader=args.fast_loader, skip_test=args.skip_test,
        save_val_predictions=args.save_val_predictions)


def default_run_name(args, prefix: str) -> str:
    parts = [prefix, args.model]
    if args.model == "hybrid":
        parts.append(args.param_mode + (f"-{args.collapse}" if args.param_mode == "static_seq" else ""))
    else:
        parts.append(args.baseline_arch)
    if args.forcings != "all":
        parts.append(args.forcings)
    if args.no_statics:
        parts.append("nostatics")
    parts += [f"h{args.hidden_size}", f"seed{args.seed}"]
    return "_".join(parts)


def validate_model_args(args) -> None:
    if args.model == "baseline" and args.param_mode != "dynamic":
        raise SystemExit("--param-mode only applies to --model hybrid")
    if args.param_mode == "static_site" and args.no_statics:
        raise SystemExit("static_site needs lat/elev statics")
