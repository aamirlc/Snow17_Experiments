"""SWE hydrologic diagnostics from daily observed / predicted series (numpy + pandas only).

Used by ``paired_stats.py`` and ``gapfill_exclusion.py``. Reviewer concern addressed:
round-2 comment 4 (statistical comparison needs clearly defined per-site, per-water-year
diagnostics) and the definitions in manuscript Section 2.3.4.

Input format: long table with columns ``site_id, date, obs, pred`` (mm). Files written by
the revision training scripts (``*_predictions_raw.csv.gz``) contain one row per
(window, target day): when the window stride is smaller than the prediction length
(stride 5, pred_length 15 in all experiments) each date is predicted by up to 3
overlapping windows with different spin-up. ``load_predictions`` therefore ALWAYS
consolidates duplicate (site_id, date) rows by averaging (obs are identical across
windows; pred is the mean of the overlapping windows). Already de-duplicated
``*_predictions_daily.csv.gz`` files pass through unchanged.

Definitions (per site and water year, WY = Oct 1 - Sep 30, labelled by the end year):
* peak SWE magnitude error  = max(pred) - max(obs)                          [mm]
* peak timing error         = date(argmax pred) - date(argmax obs)           [days]
  (first occurrence of the maximum; negative = model peaks early)
* melt-out date (threshold c) = first date AFTER the series' own peak with SWE < c mm
  (c in 1, 5, 10, 15 mm). If SWE never falls below c within the WY the melt-out is
  censored and the diagnostic is NaN for that year (counted in ``*_censored``).
* melt-out duration error   = (t_out_pred - t_peak_pred) - (t_out_obs - t_peak_obs) [days]
Water years are used only if they have >= ``min_days`` daily values (default 300), cover Nov 1-Jul 31, and an
observed peak >= ``min_peak_obs`` mm (default 10 mm; ephemeral/no-snow years have no
defined peak or melt-out). KGE/NSE/RMSE/bias are computed per site over the full daily
test series, not per water year (as in the manuscript).
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

THRESHOLDS = (1, 5, 10, 15)


def series_metrics(o, p) -> Dict[str, float]:
    """NSE, KGE (Gupta et al. 2009), RMSE (mm), mean bias (mm)."""
    o = np.asarray(o, float)
    p = np.asarray(p, float)
    m = np.isfinite(o) & np.isfinite(p)
    o, p = o[m], p[m]
    if len(o) < 2:
        return {"NSE": np.nan, "KGE": np.nan, "RMSE": np.nan, "bias": np.nan}
    so, sp = o.std(), p.std()
    nse = 1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2) if so > 0 else np.nan
    # constant prediction (e.g. zero SWE throughout) at a site with varying observations: the
    # correlation is undefined; set it to 0 so the site gets a finite, failing KGE (1 - sqrt(3)
    # for a zero prediction) instead of being dropped. Constant observations stay undefined.
    r = np.corrcoef(o, p)[0, 1] if (so > 0 and sp > 0) else (0.0 if so > 0 else np.nan)
    beta = p.mean() / o.mean() if o.mean() != 0 else np.nan
    alpha = sp / so if so > 0 else np.nan
    kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    return {"NSE": float(nse), "KGE": float(kge), "RMSE": float(np.sqrt(np.mean((o - p) ** 2))),
            "bias": float(np.mean(p - o))}


def load_predictions(path: str, obs_col: str = "obs", pred_col: str = "pred",
                     site_col: Optional[str] = None, date_col: str = "date") -> pd.DataFrame:
    """Read a long prediction file and consolidate duplicate (site_id, date) rows by mean.

    Also accepts the legacy column names used in the paper notebooks
    (``observation``/``prediction`` or ``predicted``)."""
    df = pd.read_csv(path)
    ren = {}
    if site_col and site_col != "site_id":
        ren[site_col] = "site_id"
    for c, n in [("observation", "obs"), ("prediction", "pred"), ("predicted", "pred"),
                 (obs_col, "obs"), (pred_col, "pred"), (date_col, "date")]:
        if c in df.columns and n not in df.columns and c != n:
            ren[c] = n
    df = df.rename(columns=ren)
    if "site_id" not in df.columns:
        for c in ["site", "basin", "basins"]:
            if c in df.columns:
                df = df.rename(columns={c: "site_id"})
                break
    df["date"] = pd.to_datetime(df["date"]).dt.round("D")
    return consolidate(df)


def consolidate(df: pd.DataFrame) -> pd.DataFrame:
    """Average duplicate (site_id, date) rows (overlapping prediction windows)."""
    num = [c for c in df.columns if c not in ("site_id", "date", "window", "fold") and
           pd.api.types.is_numeric_dtype(df[c])]
    g = df.groupby(["site_id", "date"], sort=True)
    out = g[num].mean()
    if "n_windows" in out.columns:
        out["n_windows"] = g["n_windows"].sum()
    else:
        out["n_windows"] = g.size()
    if "fold" in df.columns:
        out["fold"] = g["fold"].first()
    return out.reset_index()


def water_year(dates: pd.Series) -> pd.Series:
    d = pd.to_datetime(dates)
    return d.dt.year + (d.dt.month >= 10).astype(int)


def _melt_out(vals: np.ndarray, ipk: int, thr: float) -> Optional[int]:
    after = np.where(vals[ipk:] < thr)[0]
    return None if len(after) == 0 else int(ipk + after[0])


def year_diagnostics(dates: np.ndarray, obs: np.ndarray, pred: np.ndarray,
                     thresholds: Iterable[float] = THRESHOLDS) -> Dict[str, float]:
    """Diagnostics for one site-water-year (arrays sorted by date)."""
    io, ip = int(np.nanargmax(obs)), int(np.nanargmax(pred))
    day = lambda i: dates[i].astype("datetime64[D]").astype(np.int64)  # noqa: E731
    rec = {"peak_obs": float(obs[io]), "peak_pred": float(pred[ip]),
           "peak_mag_err": float(pred[ip] - obs[io]),
           "peak_timing_err": float(day(ip) - day(io)),
           "date_peak_obs": dates[io].astype("datetime64[D]")}
    for c in thresholds:
        mo = _melt_out(obs, io, c)
        mp = _melt_out(pred, ip, c) if pred[ip] >= c else None
        rec[f"date_meltout_obs_{c:g}mm"] = dates[mo].astype("datetime64[D]") if mo is not None else np.datetime64("NaT")
        if mo is None or mp is None:
            rec[f"melt_dur_err_{c:g}mm"] = np.nan
            rec[f"melt_censored_{c:g}mm"] = 1
        else:
            rec[f"melt_dur_err_{c:g}mm"] = float((day(mp) - day(ip)) - (day(mo) - day(io)))
            rec[f"melt_censored_{c:g}mm"] = 0
    return rec


def site_year_table(daily: pd.DataFrame, obs_col="obs", pred_col="pred", min_days: int = 300,
                    min_peak_obs: float = 10.0, thresholds=THRESHOLDS,
                    cover_start: str = "11-01", cover_end: str = "07-31") -> pd.DataFrame:
    """Per site-water-year diagnostics from a de-duplicated daily table.

    A water year is used only if it has >= ``min_days`` evaluated days AND its evaluated
    dates span at least ``cover_start`` (Nov 1, in the calendar year before the water
    year) to ``cover_end`` (Jul 31). Partial years at the start or end of an evaluation
    period (e.g. a test period starting in March) would otherwise yield a spurious
    "peak" on their first day."""
    d = daily[["site_id", "date", obs_col, pred_col]].dropna().copy()
    d["date"] = pd.to_datetime(d["date"])
    d["wy"] = water_year(d["date"])
    rows = []
    for (s, wy), g in d.groupby(["site_id", "wy"], sort=True):
        if len(g) < min_days:
            continue
        g = g.sort_values("date")
        if (g["date"].iloc[0] > pd.Timestamp(f"{int(wy) - 1}-{cover_start}")
                or g["date"].iloc[-1] < pd.Timestamp(f"{int(wy)}-{cover_end}")):
            continue
        o = g[obs_col].to_numpy(float)
        p = g[pred_col].to_numpy(float)
        if np.nanmax(o) < min_peak_obs:
            continue
        rec = year_diagnostics(g["date"].to_numpy("datetime64[D]"), o, p, thresholds)
        rows.append({"site_id": s, "wy": int(wy), "n_days": len(g), **rec})
    if not rows:
        return pd.DataFrame(columns=["site_id", "wy", "n_days", "peak_obs", "peak_pred", "peak_mag_err",
                                     "peak_timing_err"] + [f"melt_dur_err_{c:g}mm" for c in thresholds])
    return pd.DataFrame(rows)


def site_metric_table(daily: pd.DataFrame, obs_col="obs", pred_col="pred") -> pd.DataFrame:
    rows = []
    for s, g in daily.groupby("site_id"):
        rows.append({"site_id": s, "n_days": len(g), **series_metrics(g[obs_col], g[pred_col])})
    return pd.DataFrame(rows)
