"""Resumable Experiment-1 SNOW-17 calibration runner (one SCE-UA calibration per site).

    python run_exp1.py --data-dir <dir with {site}.zarr> --out-dir runs/exp1_snow17 --nproc 60

Per site: <out>/opt_params/<site>.csv, <out>/logs/<site>.log, <out>/parts/<site>.{json,csv.gz}.
Sites with an existing parts/<site>.json are skipped. Aggregation (``--aggregate-only`` or at
the end of a run) writes snow17_test_predictions.csv.gz, snow17_calibration_predictions.csv.gz,
site_metrics.csv and run_config.json.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import contextlib
import datetime
import json
import multiprocessing as mp
import subprocess
import sys
import time
import traceback
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import calibration as cal  # noqa: E402
from src.utils import nse, kge, rmse as rmse_fn, bias as bias_fn  # noqa: E402,F401

SEED_BASE = 20260000


def site_seed(site):
    """Deterministic per-site seed."""
    return (SEED_BASE + zlib.crc32(site.encode())) % (2 ** 31 - 1)


def run_site(args):
    site, data_dir, out_dir, reps, lat, elev = args
    t0 = time.time()
    parts = os.path.join(out_dir, "parts")
    seed = site_seed(site)
    rec = {"site_id": site, "seed": seed, "status": "ok"}
    try:
        with open(os.path.join(out_dir, "logs", f"{site}.log"), "w") as log, \
                contextlib.redirect_stdout(log):
            print(f"site={site} seed={seed} reps={reps} lat={lat} elev={elev} "
                  f"started={datetime.datetime.now().isoformat()}")
            data = cal.load_site(os.path.join(data_dir, f"{site}.zarr"))
            setup = cal.SpotSetup(data, lat, elev, cal.rmse, split_ratio=0.8)
            x, best_rmse, n_evals = cal.calibrate(setup, reps=reps, seed=seed)
            names = setup.param_names()
            pd.DataFrame([x], columns=names).to_csv(
                os.path.join(out_dir, "opt_params", f"{site}.csv"), index=False)
            sim_cal, sim_test = setup.run(x, "cal"), setup.run(x, "test")
            o_cal, o_test = setup.cal_true_obs, setup.test_true_obs
            rec.update(n_cal=len(o_cal), n_test=len(o_test), n_evals=n_evals, cal_rmse_best=best_rmse,
                       nse=nse(o_test, sim_test), kge=kge(o_test, sim_test),
                       rmse=rmse_fn(o_test, sim_test), bias=bias_fn(o_test, sim_test),
                       cal_nse=nse(o_cal, sim_cal), cal_kge=kge(o_cal, sim_cal),
                       cal_rmse=rmse_fn(o_cal, sim_cal), cal_bias=bias_fn(o_cal, sim_cal),
                       lat=lat, elev=elev, **{f"p_{n}": float(v) for n, v in zip(names, x)})
            df = pd.concat([
                pd.DataFrame({"site_id": site, "date": pd.to_datetime(setup.cal_date),
                              "obs": o_cal, "pred": sim_cal, "period": "cal"}),
                pd.DataFrame({"site_id": site, "date": pd.to_datetime(setup.test_date),
                              "obs": o_test, "pred": sim_test, "period": "test"})])
            df.to_csv(os.path.join(parts, f"{site}.csv.gz"), index=False)
            print(f"done nse={rec['nse']:.4f} kge={rec['kge']:.4f}")
    except Exception as e:  # keep going; record failure
        rec.update(status="failed", error=f"{type(e).__name__}: {e}")
        with open(os.path.join(out_dir, "logs", f"{site}.err"), "w") as f:
            f.write(traceback.format_exc())
    rec["wall_s"] = time.time() - t0
    tmp = os.path.join(parts, f"{site}.json.tmp")
    with open(tmp, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, os.path.join(parts, f"{site}.json"))
    return site, rec["status"], rec["wall_s"]


BOUNDS = {"scf": (0.7, 1.6), "mfmax": (0.6, 2.5), "mfmin": (0.05, 0.59), "uadj": (0.05, 0.20),
          "tipm": (0.1, 1.0), "plwhc": (0.0, 0.4), "pxtemp1": (-3.0, 0.0), "pxtemp2": (0.0, 3.0)}


def aggregate(out_dir, sites):
    parts = os.path.join(out_dir, "parts")
    recs = [json.load(open(os.path.join(parts, f"{s}.json"))) for s in sites
            if os.path.exists(os.path.join(parts, f"{s}.json"))]
    m = pd.DataFrame(recs)
    m.to_csv(os.path.join(out_dir, "site_metrics.csv"), index=False)
    ok = m[m.status == "ok"].site_id.tolist()
    dfs = [pd.read_csv(os.path.join(parts, f"{s}.csv.gz"), parse_dates=["date"]) for s in ok]
    allp = pd.concat(dfs, ignore_index=True)
    allp[allp.period == "test"][["site_id", "date", "obs", "pred"]].to_csv(
        os.path.join(out_dir, "snow17_test_predictions.csv.gz"), index=False)
    allp[allp.period == "cal"][["site_id", "date", "obs", "pred"]].to_csv(
        os.path.join(out_dir, "snow17_calibration_predictions.csv.gz"), index=False)
    return m


def git_info():
    repo = os.path.abspath(os.path.join(HERE, "..", ".."))
    def g(*a):
        return subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True).stdout.strip()
    return {"repo": repo, "commit": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "working_tree_dirty": bool(g("status", "--porcelain", "--", "models", "tests")),
            "dirty_files": g("status", "--porcelain", "--", "models", "tests").splitlines()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sites-csv", default=None)
    ap.add_argument("--locations-csv", default=None)
    ap.add_argument("--reps", type=int, default=5000)
    ap.add_argument("--nproc", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--aggregate-only", action="store_true")
    a = ap.parse_args()
    root = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
    sites_csv = a.sites_csv or os.path.join(root, "all_of_aamirs_stuff/hybrid_model/csv_spare/cluster_assignments.csv")
    loc_csv = a.locations_csv or os.path.join(root, "all_of_aamirs_stuff/hybrid_model/csv_spare/snotel_locations.csv")
    sites = pd.read_csv(sites_csv)["site_id"].tolist()
    if a.limit:
        sites = sites[:a.limit]
    loc = pd.read_csv(loc_csv).set_index("paths")
    for d in ("opt_params", "logs", "parts"):
        os.makedirs(os.path.join(a.out_dir, d), exist_ok=True)
    t_start = time.time()
    if not a.aggregate_only:
        todo = [(s, a.data_dir, a.out_dir, a.reps, float(loc.loc[s, "latitude"]), float(loc.loc[s, "elevation"]))
                for s in sites if not os.path.exists(os.path.join(a.out_dir, "parts", f"{s}.json"))]
        print(f"{len(sites)} sites, {len(todo)} to run, nproc={a.nproc}", flush=True)
        with mp.Pool(a.nproc, maxtasksperchild=1) as pool:
            for i, (s, st, w) in enumerate(pool.imap_unordered(run_site, todo), 1):
                print(f"[{i}/{len(todo)}] {s} {st} {w:.0f}s", flush=True)
    m = aggregate(a.out_dir, sites)
    import spotpy, scipy, xarray
    cfg = {"git": git_info(), "data_dir": os.path.abspath(a.data_dir), "sites_csv": sites_csv,
           "locations_csv": loc_csv, "n_sites": len(sites), "reps": a.reps,
           "sceua": cal.SCEUA_KWARGS, "objective": "RMSE (calibration period)", "split": "first 80% calibration / last 20% test, chronological, after dropna",
           "rain_snow": "linear", "ripeness": "anderson (qw + w_q)", "fixed": {"nmf": cal.NMF, "mbase": cal.MBASE, "dt": cal.DT},
           "bounds": BOUNDS, "seed": f"per site: (20260000 + crc32(site_id)) % (2**31-1); column 'seed' in site_metrics.csv",
           "test_state": "model re-initialised (empty pack) at the start of the test period, as in the published evaluation",
           "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                        "spotpy": spotpy.__version__, "xarray": xarray.__version__},
           "wall_s_median_per_site": float(m.wall_s.median()), "wall_s_mean_per_site": float(m.wall_s.mean()),
           "n_failed": int((m.status != "ok").sum()),
           "finished": datetime.datetime.now().isoformat()}
    with open(os.path.join(a.out_dir, "run_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print("aggregated", flush=True)


if __name__ == "__main__":
    main()
