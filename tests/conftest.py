"""Shared helpers for the SNOW-17 / ParameterLSTM tests (synthetic forcing only, no data files)."""
import datetime as dt_mod
import importlib.util
import os
import sys

import numpy as np
import pytest
import torch

os.environ.setdefault("MPLBACKEND", "Agg")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HYBRID_DIR = os.path.join(REPO, "models", "hybrid_model")
STANDALONE_FILE = os.path.join(REPO, "models", "standalone_snow_model", "src", "snow17.py")

# the hybrid code imports `src.*` and `utils` relative to models/hybrid_model
if HYBRID_DIR not in sys.path:
    sys.path.insert(0, HYBRID_DIR)


def _load_standalone():
    # loaded by path: the standalone model also lives in a package called `src`
    spec = importlib.util.spec_from_file_location("standalone_snow17", STANDALONE_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


standalone = _load_standalone()

from src.diff_snow17 import SNOW17Diff  # noqa: E402

# A plausible, fixed SNOW-17 parameter set (inside the calibration bounds)
PARAMS = dict(scf=1.1, uadj=0.1, mbase=0.0, mfmax=1.2, mfmin=0.3, tipm=0.2,
              nmf=0.15, plwhc=0.05, pxtemp1=-1.0, pxtemp2=2.0)
DT = 24


def dates_from(start, n):
    start = dt_mod.datetime(*start) if isinstance(start, tuple) else start
    return [start + dt_mod.timedelta(days=i) for i in range(n)]


def doy(dates):
    return np.array([d.timetuple().tm_yday for d in dates], dtype=np.float64)


def run_standalone(dates, prec, tair, lat=40.0, elevation=2000.0, **params):
    p = {**PARAMS, **params}
    swe, outflow = standalone.snow17(dates, np.asarray(prec, float), np.asarray(tair, float),
                                     lat=lat, elevation=elevation, dt=DT, **p)
    return swe, outflow


def run_diff(dates_or_doy, prec, tair, lat=40.0, elevation=2000.0, model=None,
             return_outflow=True, **params):
    """Run SNOW17Diff with constant parameters expanded to full (…, seq) tensors."""
    model = model or SNOW17Diff(ripe_condition="standalone", rain_snow="linear")
    p = {**PARAMS, **params}
    prec = torch.as_tensor(np.asarray(prec, float))
    tair = torch.as_tensor(np.asarray(tair, float))
    if isinstance(dates_or_doy, (list, tuple)) and isinstance(dates_or_doy[0], dt_mod.datetime):
        time = torch.as_tensor(doy(dates_or_doy))
    else:
        time = torch.as_tensor(np.asarray(dates_or_doy, float))
    time = torch.broadcast_to(time, prec.shape)
    full = {k: torch.full(prec.shape, float(v), dtype=torch.float64) for k, v in p.items()}
    out = model(time, prec, tair, lat, elevation, DT,
                full["scf"], full["uadj"], full["mbase"], full["mfmax"], full["mfmin"],
                full["tipm"], full["nmf"], full["plwhc"], full["pxtemp1"], full["pxtemp2"],
                return_outflow=return_outflow)
    if return_outflow:
        return out[0].numpy(), out[1].numpy()
    return out.numpy()


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
