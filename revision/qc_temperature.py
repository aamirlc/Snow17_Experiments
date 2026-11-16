#!/usr/bin/env python
"""Quality-control and re-fill of SNOTEL daily temperature (TAVG, TMAX, TMIN).

Why: the raw SNOTEL zarr stores contain sensor-failure *episodes* (stuck values, sentinel
values such as 128.7 / 2713.7 / -51.3, Fahrenheit-looking periods, placeholder 0.0 runs in the
1980s, ...) that the original preprocessing did not remove.  This script flags them with a
documented rule set, replaces the flagged values by a per-site, per-variable median quantile
regression on ERA5 t2m (the method described in manuscript Sec. 2.1), and writes a cleaned copy
of the dataset.  WTEQ and PRCPSA are never modified.  NaNs are never filled (the model loaders
``dropna()``, so filling NaNs would change the set of usable rows).

Rules (applied per site, on non-NaN values only)
  range      TAVG outside [-50, 40], TMAX outside [-50, 50], TMIN outside [-60, 40]  (degC),
             or any value exactly +-50.0 (logger sentinel)
  consist    TMAX < TMIN - 0.5, or TAVG outside [TMIN - 1, TMAX + 1]  (flags all three vars that day)
  stuck      >= 5 consecutive valid observations (<= 3 calendar days apart) with an identical
             value in a variable (flags that variable)
  era5       |value - ERA5-regression prediction| > ERA5_THRESH (TAVG 15, TMAX/TMIN 20 degC; OLS on
             ERA5 daily mean/max/min fitted on unflagged days, 2 passes) on days not already
             flagged; a lone exceedance (no other within +-3 days) needs > THRESH + 10.
             Only where ERA5 exists (ERA5 ends 2021-08-31).
  episode    flagged days (any rule, any variable) <= 7 days apart are merged into one episode and
             the whole episode is flagged for TAVG, TMAX and TMIN.
Fill: for each variable a QuantReg (tau = .1,.25,.5,.75,.9) of the observed value on the ERA5
daily statistic (mean / max / min of hourly t2m, degC) is fitted on unflagged days; the median of
the five fitted values replaces the flagged value.  Flagged days without ERA5 (ERA5 ends
2021-08-31) are filled from a per-site harmonic-climatology median regression (rule suffix
'+clim').  Filled TMIN/TMAX are finally made consistent with the filled TAVG.

Usage: qc_temperature.py --in-dir DATA/snotel_raw --era5-dir DATA/era5_raw/t2m --out-dir OUT/snotel_raw
       [--sites file.csv|a,b,c] [--workers 16] [--log OUT/qc_log.csv]
"""
import argparse
import os
import shutil
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

TEMP = ["TAVG", "TMAX", "TMIN"]
LIMITS = {"TAVG": (-50.0, 40.0), "TMAX": (-50.0, 50.0), "TMIN": (-60.0, 40.0)}
STUCK_MIN = 5
STUCK_MAX_CAL_GAP = 3
MERGE_DAYS = 7
CONS_TOL = 0.5
ERA5_THRESH = {"TAVG": 15.0, "TMAX": 20.0, "TMIN": 20.0}
ERA5_ISOLATED_EXTRA = 10.0   # a lone exceedance (no other within +-3 d) must exceed THRESH + this
ERA5_PASSES = 2
USE_ERA5_RULE = True
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
ERA5_STAT = {"TAVG": "mean", "TMAX": "max", "TMIN": "min"}
MIN_FIT = 100


# ----------------------------------------------------------------------------- IO
def read_site(path):
    import xarray as xr
    ds = xr.open_zarr(path)
    df = ds.to_dataframe()
    return df


def era5_daily(path):
    """Daily mean/max/min of hourly ERA5 t2m in degC (UTC days)."""
    import xarray as xr
    if not os.path.exists(path):
        return None
    t = xr.open_zarr(path)["t2m"].to_series().astype("float64")
    t = t - 273.15 if np.nanmedian(t.values) > 100 else t
    g = t.groupby(t.index.floor("D"))
    out = pd.DataFrame({"mean": g.mean(), "max": g.max(), "min": g.min()})
    out.index.name = "datetime"
    return out


# ----------------------------------------------------------------------------- flags
def stuck_flags(s):
    """Boolean Series: valid obs belonging to a run of >= STUCK_MIN identical values."""
    v = s.dropna()
    out = pd.Series(False, index=s.index)
    if len(v) < STUCK_MIN:
        return out
    day = v.index.values.astype("datetime64[D]").astype(np.int64)
    val = v.values
    new = np.ones(len(v), bool)
    new[1:] = (val[1:] != val[:-1]) | (np.diff(day) > STUCK_MAX_CAL_GAP)
    gid = np.cumsum(new)
    sz = np.bincount(gid)[gid]
    out.loc[v.index[sz >= STUCK_MIN]] = True
    return out


def direct_flags(df):
    """Per-variable day flags from the range / consistency / stuck rules.
    Returns dict rule -> DataFrame(bool, cols TEMP) (consist is identical across cols)."""
    idx = df.index
    rng = pd.DataFrame(False, index=idx, columns=TEMP)
    stk = pd.DataFrame(False, index=idx, columns=TEMP)
    for v in TEMP:
        lo, hi = LIMITS[v]
        # exact +-50.0 are logger sentinels (frequent in the data), so they count as invalid
        rng[v] = (df[v] < lo) | (df[v] > hi) | (df[v].abs() == 50.0)
        stk[v] = stuck_flags(df[v])
    cons = ((df.TMAX < df.TMIN - CONS_TOL) |
            (df.TAVG < df.TMIN - 1) | (df.TAVG > df.TMAX + 1))
    consd = pd.DataFrame({v: cons for v in TEMP})
    return {"range": rng, "consist": consd, "stuck": stk}


def merge_episodes(day_flag):
    """day_flag: bool Series (index = dates).  Returns bool Series of episode-closed flags and
    the episode id per day (0 = none)."""
    f = day_flag.values
    idx = day_flag.index
    pos = np.flatnonzero(f)
    ep = np.zeros(len(f), int)
    out = np.zeros(len(f), bool)
    if len(pos) == 0:
        return pd.Series(out, idx), pd.Series(ep, idx)
    days = idx.values.astype("datetime64[D]").astype(np.int64)
    k = 0
    start = pos[0]
    last = pos[0]
    spans = []
    for p in pos[1:]:
        if days[p] - days[last] <= MERGE_DAYS:
            last = p
        else:
            spans.append((start, last))
            start = last = p
    spans.append((start, last))
    for k, (a, b) in enumerate(spans, 1):
        out[a:b + 1] = True
        ep[a:b + 1] = k
    return pd.Series(out, idx), pd.Series(ep, idx)


# ----------------------------------------------------------------------------- fit / fill
def _design_era5(x):
    return np.column_stack([np.ones(len(x)), x])


def _harm(idx):
    doy = idx.dayofyear.values / 365.25 * 2 * np.pi
    return np.column_stack([np.ones(len(idx)), np.sin(doy), np.cos(doy), np.sin(2 * doy), np.cos(2 * doy)])


def fit_median_qr(X, y, Xnew):
    """Median over QUANTILES of statsmodels QuantReg predictions."""
    import statsmodels.api as sm
    preds = []
    for q in QUANTILES:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = sm.QuantReg(y, X).fit(q=q, max_iter=2000)
        preds.append(Xnew @ res.params)
    return np.median(np.vstack(preds), axis=0)


def predict_series(df, era5, ok_mask, var, target_idx):
    """Prediction for `var` at target_idx from ERA5 QR (fitted on ok_mask days), harmonic
    climatology QR for dates without ERA5.  Returns (pred array, used_clim bool array)."""
    pred = np.full(len(target_idx), np.nan)
    clim = np.zeros(len(target_idx), bool)
    if era5 is not None:
        e = era5[ERA5_STAT[var]].reindex(df.index)
        m = ok_mask & df[var].notna() & e.notna()
        if m.sum() >= MIN_FIT:
            X = _design_era5(e[m].values)
            ee = era5[ERA5_STAT[var]].reindex(target_idx)
            has = ee.notna().values
            if has.any():
                pred[has] = fit_median_qr(X, df[var][m].values, _design_era5(ee.values[has]))
    miss = np.isnan(pred)
    if miss.any():
        m = ok_mask & df[var].notna()
        if m.sum() >= MIN_FIT:
            pred[miss] = fit_median_qr(_harm(df.index[m]), df[var][m].values, _harm(target_idx[miss]))
            clim[miss] = True
    return pred, clim


def ols_pred(df, era5, ok, var):
    """Cheap OLS ERA5 prediction used only to screen the ERA5-anomaly rule."""
    e = era5[ERA5_STAT[var]].reindex(df.index)
    m = ok & df[var].notna() & e.notna()
    if m.sum() < MIN_FIT:
        return None
    b = np.polyfit(e[m].values, df[var][m].values, 1)
    return pd.Series(np.polyval(b, e.values), df.index)


def qc_site(df, era5, use_era5_rule=USE_ERA5_RULE):
    """Returns (new_df, log_rows(list of dicts), info dict)."""
    d = direct_flags(df)
    direct = d["range"] | d["consist"] | d["stuck"]
    day = direct.any(axis=1)
    ep_day, ep_id = merge_episodes(day)
    era_flag = pd.DataFrame(False, index=df.index, columns=TEMP)
    if use_era5_rule and era5 is not None:
        for _ in range(ERA5_PASSES):
            ok = ~ep_day
            for v in TEMP:
                p = ols_pred(df, era5, ok, v)
                if p is None:
                    continue
                r = (df[v] - p).where(ok)
                ex = (r.abs() > ERA5_THRESH[v]).astype(int)
                nb = ex.rolling(7, center=True, min_periods=1).sum() - ex
                strong = r.abs() > ERA5_THRESH[v] + ERA5_ISOLATED_EXTRA
                era_flag[v] |= (ex.astype(bool) & ((nb > 0) | strong))
            ep_day, ep_id = merge_episodes(day | era_flag.any(axis=1))
    flagged = pd.DataFrame({v: ep_day & df[v].notna() for v in TEMP})
    new = df.copy()
    rows = []
    if flagged.values.any():
        ok = ~ep_day
        tgt = df.index[ep_day.values]
        preds, clims = {}, {}
        for v in TEMP:
            preds[v], clims[v] = predict_series(df, era5, ok, v, tgt)
        P = pd.DataFrame(preds, index=tgt)
        C = pd.DataFrame(clims, index=tgt)
        # make filled TMIN/TMAX consistent with filled TAVG
        P["TMIN"] = np.minimum(P.TMIN, P.TAVG)
        P["TMAX"] = np.maximum(P.TMAX, P.TAVG)
        for v in TEMP:
            fl = flagged[v].loc[tgt].values
            vals = P[v].values
            ok_fill = fl & ~np.isnan(vals)
            new.loc[tgt[ok_fill], v] = vals[ok_fill]
            for t, o, f, cl in zip(tgt[ok_fill], df.loc[tgt[ok_fill], v].values, vals[ok_fill], C[v].values[ok_fill]):
                direct_rules = [r for r in ("range", "stuck") if d[r].at[t, v]]
                if d["consist"].at[t, v]:
                    direct_rules.append("consist")
                if era_flag.at[t, v]:
                    direct_rules.append("era5")
                rule = "+".join(direct_rules) if direct_rules else "episode"
                rows.append(dict(variable=v, date=t.strftime("%Y-%m-%d"), original_value=o,
                                 filled_value=f, rule=rule + ("+clim" if cl else "")))
    info = dict(n_flag={v: int(flagged[v].sum()) for v in TEMP},
                n_unfilled=int(flagged.values.sum() - len(rows)),
                ep_id=ep_id, ep_day=ep_day)
    return new, rows, info


def final_check(new, era5):
    """Re-run direct rules (no ERA5 rule) on cleaned data -> number of flagged valid values."""
    d = direct_flags(new)
    day = (d["range"] | d["consist"] | d["stuck"])
    return int(day.values.sum())


# ----------------------------------------------------------------------------- driver
def episodes_table(site, ep_id, ep_day, df, flagged_n):
    rows = []
    for k in sorted(set(ep_id[ep_day].values)):
        idx = ep_id.index[ep_id.values == k]
        rows.append(dict(site_id=site, start=idx[0].strftime("%Y-%m-%d"), end=idx[-1].strftime("%Y-%m-%d"),
                         n_days=int((idx[-1] - idx[0]).days + 1)))
    return rows


def process_site(args):
    site, in_dir, era5_dir, out_dir, use_era5_rule = args
    src = os.path.join(in_dir, site + ".zarr")
    dst = os.path.join(out_dir, site + ".zarr")
    df = read_site(src)
    era5 = era5_daily(os.path.join(era5_dir, site + ".zarr"))
    new, rows, info = qc_site(df, era5, use_era5_rule)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)            # byte-for-byte copy keeps metadata/encoding/dtypes
    changed = False
    if rows:
        import zarr
        g = zarr.open_group(dst, mode="r+")
        for v in TEMP:
            nv = new[v].values
            ov = df[v].values
            if not np.array_equal(nv, ov, equal_nan=True):
                g[v][:] = nv.astype(g[v].dtype)
                changed = True
    for r in rows:
        r["site_id"] = site
    eps = episodes_table(site, info["ep_id"], info["ep_day"], df, info["n_flag"])
    n_valid = {v: int(df[v].notna().sum()) for v in TEMP}
    summ = dict(site_id=site, n_days=len(df), n_episode_days=int(info["ep_day"].sum()),
                n_unfilled=info["n_unfilled"], changed=changed,
                **{f"n_valid_{v}": n_valid[v] for v in TEMP},
                **{f"n_replaced_{v}": info["n_flag"][v] for v in TEMP})
    # flagged-but-NaN days stay NaN; rows count = non-NaN flagged values that were replaced
    return site, rows, eps, summ


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", required=True, help="directory with <site>.zarr (snotel_raw)")
    ap.add_argument("--out-dir", required=True, help="output directory for cleaned <site>.zarr")
    ap.add_argument("--era5-dir", default=None, help="ERA5 t2m dir (default: <in-dir>/../era5_raw/t2m)")
    ap.add_argument("--sites", default=None, help="csv with site_id column, or comma list; default all stores")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--log", default=None, help="qc_log.csv path (default <out-dir>/../qc_log.csv)")
    ap.add_argument("--no-era5-rule", action="store_true")
    a = ap.parse_args()
    era5_dir = a.era5_dir or os.path.join(os.path.dirname(os.path.abspath(a.in_dir)), "era5_raw", "t2m")
    allsites = sorted(f[:-5] for f in os.listdir(a.in_dir) if f.endswith(".zarr"))
    if a.sites:
        sites = (pd.read_csv(a.sites).site_id.tolist() if a.sites.endswith(".csv") else a.sites.split(","))
        sites = sorted(set(sites))
    else:
        sites = allsites
    os.makedirs(a.out_dir, exist_ok=True)
    jobs = [(s, a.in_dir, era5_dir, a.out_dir, not a.no_era5_rule) for s in sites]
    if a.workers > 1:
        with ProcessPoolExecutor(min(a.workers, 32)) as ex:
            res = list(ex.map(process_site, jobs, chunksize=2))
    else:
        res = [process_site(j) for j in jobs]
    log = pd.DataFrame([r for _, rows, _, _ in res for r in rows],
                       columns=["site_id", "variable", "date", "original_value", "filled_value", "rule"])
    logp = a.log or os.path.join(os.path.dirname(os.path.abspath(a.out_dir)), "qc_log.csv")
    log = log.sort_values(["site_id", "variable", "date"]) if len(log) else log
    log.to_csv(logp, index=False, float_format="%.6g")
    base = os.path.splitext(logp)[0]
    pd.DataFrame([e for _, _, eps, _ in res for e in eps]).to_csv(base.replace("qc_log", "qc_episodes") + ".csv" if "qc_log" in base else base + "_episodes.csv", index=False)
    pd.DataFrame([s for _, _, _, s in res]).to_csv(base.replace("qc_log", "qc_site_summary") + ".csv" if "qc_log" in base else base + "_site_summary.csv", index=False)
    print(f"{len(sites)} sites, {len(log)} values replaced, "
          f"{sum(s['changed'] for *_, s in res)} stores changed, "
          f"{sum(s['n_unfilled'] for *_, s in res)} flagged values left unfilled")


if __name__ == "__main__":
    main()
