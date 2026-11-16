""" Calibrating SNOW17 for SNOTEL sites (Experiment 1 benchmark).

Chronological split: the first ``split_ratio`` (default 0.8) of the gap-removed
record is the calibration period, the remaining 20 % is the evaluation (test)
period. SCE-UA with an RMSE objective.

Fixes relative to the originally published run:
  * parameters are unpacked in the order they are DECLARED in ``SpotSetup``
    (spotpy hands them over in that order); previously ``simulation`` assumed
    (scf, uadj, mfmax, mfmin, ...) and so searched wrong ranges;
  * ``self.cal_*`` attributes exist (they had been commented out);
  * the 80/10/10 validation/test split is replaced by the 80/20 split that was
    actually used for evaluation.
"""

import argparse
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd
import spotpy
import xarray as xr
from spotpy.objectivefunctions import rmse
from spotpy.parameter import Uniform, get_parameters_array

import importlib.util  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, rel):
    # loaded by path: the hybrid model also has a top-level package called `src`
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


snow17 = _load("standalone_snow17", "src/snow17.py").snow17
_utils = _load("standalone_utils", "src/utils.py")
nse = _utils.nse

# SCE-UA settings of the published run
SCEUA_KWARGS = dict(ngs=7, kstop=5, peps=0.1, pcento=0.01)
NMF = 0.15
MBASE = 0.0
DT = 24


def load_site(zarr_path):
    """Gap-removed daily record: dates (datetime), precip (mm), tair (degC), swe (mm)."""
    df = xr.open_zarr(zarr_path).to_dataframe().dropna()
    dates = df.index.to_pydatetime() if isinstance(df.index, pd.DatetimeIndex) \
        else pd.DatetimeIndex(df.index.get_level_values('datetime')).to_pydatetime()
    return (np.asarray(dates), df['PRCPSA'].values * 1000.0, df['TAVG'].values,
            df['WTEQ'].values * 1000.0)


class SpotSetup(object):

    """Calibration setup class"""

    # NOTE: spotpy orders parameters as declared here. ``PARAM_NAMES`` is derived
    # from the declarations and is what ``simulation`` unpacks against.
    scf = Uniform(low=0.7, high=1.6)
    mfmax = Uniform(low=0.6, high=2.5)
    mfmin = Uniform(low=0.05, high=0.59)
    uadj = Uniform(low=0.05, high=0.20)  # Anderson 2006
    tipm = Uniform(low=0.1, high=1.0)  # Anderson 2006
    plwhc = Uniform(low=0, high=0.4)  # Anderson 2006
    pxtemp1 = Uniform(low=-3, high=0)
    pxtemp2 = Uniform(low=0, high=3)
    # nmf (0.15) and mbase (0.0) are fixed

    def __init__(self, data, latitude, elevation, obj_func=None, split_ratio=0.8):
        """data: (dates, precip_mm, tair_C, swe_mm) from :func:`load_site` (or a zarr path)."""
        if isinstance(data, (str, os.PathLike)):
            data = load_site(data)
        self.obj_func = obj_func
        self.latitude = latitude
        self.elevation = elevation
        self.split_ratio = split_ratio
        self.date, self.pr, self.tair, self.true_obs = data

        n = len(self.date)
        k = int(n * split_ratio)
        self.split_index = k
        self.cal_date, self.cal_pr, self.cal_tair, self.cal_true_obs = (
            self.date[:k], self.pr[:k], self.tair[:k], self.true_obs[:k])
        self.test_date, self.test_pr, self.test_tair, self.test_true_obs = (
            self.date[k:], self.pr[k:], self.tair[k:], self.true_obs[k:])

    def param_names(self):
        return [str(n) for n in get_parameters_array(self)['name']]

    def named_params(self, x):
        names = list(getattr(x, '_fields', None) or self.param_names())  # spotpy passes a namedtuple
        assert len(names) == len(x) == 8, names
        return dict(zip(names, (float(v) for v in x)))

    def run(self, x, period='cal'):
        """Run SNOW-17 on the 'cal' or 'test' period (fresh state at the period start)."""
        p = self.named_params(x)
        date, pr, tair = ((self.test_date, self.test_pr, self.test_tair) if period == 'test'
                          else (self.cal_date, self.cal_pr, self.cal_tair))
        swe, out = snow17(date, pr, tair, lat=self.latitude, elevation=self.elevation, dt=DT,
                          scf=p['scf'], uadj=p['uadj'], mbase=MBASE, mfmax=p['mfmax'],
                          mfmin=p['mfmin'], tipm=p['tipm'], nmf=NMF, plwhc=p['plwhc'],
                          pxtemp1=p['pxtemp1'], pxtemp2=p['pxtemp2'])
        return swe

    def simulation(self, x, validation=False):
        """Snow 17 simulation run (spotpy interface); parameters in declared order"""
        return self.run(x, 'test' if validation else 'cal')

    def evaluation(self, validation=False):
        return self.test_true_obs if validation else self.cal_true_obs

    def objectivefunction(self, simulation, evaluation, params=None):
        if not self.obj_func:
            return rmse(evaluation, simulation)
        return self.obj_func(evaluation, simulation)


def calibrate(setup, reps=5000, seed=0, dbname='sceua_tmp'):
    """Run SCE-UA (seeded); returns (best params in declared order, best RMSE, n_evaluations)."""
    np.random.seed(seed)
    sampler = spotpy.algorithms.sceua(setup, dbname=dbname, dbformat='ram', save_sim=False)
    sampler.sample(reps, **SCEUA_KWARGS)
    res = sampler.getdata()
    best = spotpy.analyser.get_best_parameterset(res, maximize=False)[0]
    names = setup.param_names()
    x = np.array([best[i] for i in range(len(names))], dtype=float)
    like = np.asarray(res['like1'], dtype=float)
    return x, float(np.nanmin(like)), int(len(like))


def main(zarr_path, latitude, elevation, reps, split_ratio, out_csv=None):
    setup = SpotSetup(zarr_path, latitude, elevation, rmse, split_ratio=split_ratio)
    x, best_rmse, nrep = calibrate(setup, reps)
    if out_csv:
        pd.DataFrame([x], columns=setup.param_names()).to_csv(out_csv, index=False)
    sim_cal, sim_test = setup.run(x, 'cal'), setup.run(x, 'test')
    print(f'\nCalibration NSE: {nse(setup.cal_true_obs, sim_cal):.4f}\n'
          f'Test NSE: {nse(setup.test_true_obs, sim_test):.4f}  (evals={nrep}, rmse={best_rmse:.3f})')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Calibrate SNOW-17 at one site.')
    parser.add_argument('zarr_path', type=str)
    parser.add_argument('--lat', type=float, required=True)
    parser.add_argument('--elev', type=float, required=True, help='metres')
    parser.add_argument('--reps', type=int, default=5000)
    parser.add_argument('--split_ratio', type=float, default=0.8)
    parser.add_argument('--out_csv', type=str, default=None)
    a = parser.parse_args()
    main(a.zarr_path, a.lat, a.elev, a.reps, a.split_ratio, a.out_csv)
