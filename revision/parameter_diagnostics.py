"""Diagnostics of the LSTM-predicted SNOW-17 parameters.

Reviewer concern addressed (round 2, comment 5): the parameter analysis "does not yet
demonstrate physically or process-meaningful behavior". Requested: representative-site
time series, direct per-site comparison with the site-wise calibrated parameters, the
EFFECTIVE melt factor after SNOW-17's own seasonal modulation, masking of days on which a
parameter is hydrologically inactive, boundary saturation, inter-parameter correlations,
and variability across sites / climate regimes.

Input
* ``--pred``: hybrid prediction table written by the revision training scripts
  (``*_predictions_raw.csv.gz`` or ``*_predictions_daily.csv.gz``) with columns
  site_id, date, obs, pred, scf, uadj, mfmax, mfmin, tipm, plwhc, pxtemp1, pxtemp2,
  precip (mm/d), tavg (C). Parameters are in physical units (after the sigmoid). Overlapping
  windows are consolidated by averaging per (site, date) (see swe_diagnostics.py).
* ``--calibrated-csv`` (site_id + the 8 parameter columns) and/or ``--calibrated-dir``
  (``calibration.py`` output: one ``<site>.csv`` per site holding the SPOTPY best set in
  the SpotSetup order scf, mfmax, mfmin, uadj, tipm, plwhc, pxtemp1, pxtemp2).
* ``--site-meta``: CSV with site_id (or paths), latitude [, elevation, region]. If no region
  column, the SI S6 state regions are used.

Definitions
* Effective non-rain melt factor (SNOW-17 melt_function, dt = 24 h):
    MF_eff = dt/6 * (SV * AV * (MFMAX - MFMIN) + MFMIN),  SV = 0.5 sin(2 pi (J - 80)/365) + 0.5,
  AV = 1 for latitude < 54 N (all sites here), else the Anderson ramp. [mm C^-1 d^-1]
  The calibrated MF_eff uses the site's constant MFMAX/MFMIN with the same SV, so any
  LSTM-vs-calibrated difference in seasonality is in ADDITION to the prescribed one.
* Activity masks ("parameter can influence simulated SWE on that day"):
    snow-on      : simulated SWE > ``--swe-thr`` mm (model state; ``--active-basis obs`` to
                   use observed SWE instead)
    MFMAX, MFMIN, MF_eff, TIPM, PLWHC : snow-on
    SCF          : precip > 0 and tavg <= 5 C (snowfall possible)
    PXTEMP1/2    : precip > 0 and -5 <= tavg <= 5 C (partitioning sensitive band; outside it
                   the snow fraction is ~0 or ~1 for any thresholds within the bounds)
    UADJ         : snow-on and precip > 0.25*dt = 6 mm (rain-on-snow melt branch)
* Bound saturation: value within 1 % of the parameter range of the lower or upper limit.
* Climate regime: terciles of site mean DJF air temperature (cold / intermediate / warm),
  and 'low-snow' for sites whose median annual observed peak SWE < ``--low-snow-mm``.

Outputs (``--out-dir``): CSVs param_bounds.csv, param_site_summary.csv,
param_vs_calibrated.csv, param_vs_calibrated_stats.csv, param_corr_pooled.csv,
param_corr_site_median.csv, param_by_group.csv, mf_eff_monthly.csv,
representative_sites.csv, representative_series.csv; figures fig_representative_sites.png,
fig_mf_eff_seasonal.png, fig_param_vs_calibrated.png, fig_param_corr.png,
fig_param_by_region.png, fig_bounds.png.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

import swe_diagnostics as sd

PARAMS = ["scf", "uadj", "mfmax", "mfmin", "tipm", "plwhc", "pxtemp1", "pxtemp2"]
LIMITS = {"scf": (0.7, 1.6), "uadj": (0.05, 0.2), "mfmax": (0.6, 2.5), "mfmin": (0.05, 0.59),
          "tipm": (0.1, 1.0), "plwhc": (0.0, 0.4), "pxtemp1": (-3.0, 0.0), "pxtemp2": (0.0, 3.0)}
SPOTPY_ORDER = ["scf", "mfmax", "mfmin", "uadj", "tipm", "plwhc", "pxtemp1", "pxtemp2"]
LABEL = {"scf": "SCF", "uadj": "UADJ", "mfmax": "MFMAX", "mfmin": "MFMIN", "tipm": "TIPM",
         "plwhc": "PLWHC", "pxtemp1": "PXTEMP1", "pxtemp2": "PXTEMP2", "mf_eff": "MF$_\\mathrm{eff}$"}
GEO = {"Cascades": ["WA", "OR"], "Sierra Nevada & Great Basin": ["CA", "NV"],
       "Rocky Mountains": ["CO", "WY", "MT"], "Intermountain West": ["UT", "ID", "AZ", "NM", "SD"]}
DT = 24.0


# ----------------------------------------------------------------------------- physics
def seasonal_sv(doy):
    return 0.5 * np.sin(2 * np.pi * (np.asarray(doy, float) - 80.0) / 365.0) + 0.5


def av_factor(doy, lat):
    doy = np.asarray(doy, float)
    lat = np.broadcast_to(np.asarray(lat, float), doy.shape)
    av = np.ones_like(doy)
    hi = lat >= 54
    if hi.any():
        a = np.zeros_like(doy)
        a = np.where((doy >= 117) & (doy <= 227), 1.0, a)
        a = np.where((doy >= 78) & (doy <= 116), (doy - 78) / (116 - 78), a)
        a = np.where((doy >= 228) & (doy <= 266), 1 - (doy - 228) / (266 - 228), a)
        av = np.where(hi, a, av)
    return av


def mf_eff(mfmax, mfmin, doy, lat):
    return DT / 6.0 * (seasonal_sv(doy) * av_factor(doy, lat) * (np.asarray(mfmax) - np.asarray(mfmin))
                       + np.asarray(mfmin))


# ----------------------------------------------------------------------------- IO
def load_calibrated(csv_path, dir_path):
    frames = []
    if csv_path:
        c = pd.read_csv(csv_path)
        key = next(k for k in ["site_id", "site", "paths", "basin"] if k in c.columns)
        c = c.rename(columns={key: "site_id"})
        c.columns = [x.lower().replace("par", "") if x.lower().startswith("par") else x.lower() for x in c.columns]
        frames.append(c[["site_id"] + [p for p in PARAMS if p in c.columns]])
    if dir_path:
        rows = []
        for f in sorted(os.listdir(dir_path)):
            if f.endswith(".csv"):
                fp = os.path.join(dir_path, f)
                with open(fp) as fh:
                    first = fh.readline().strip().split(",")
                try:
                    float(first[0]); has_header = False
                except ValueError:
                    has_header = True
                if has_header:  # opt_params/<site>.csv written with a header row (parameter names)
                    t = pd.read_csv(fp)
                    t.columns = [x.strip().lower() for x in t.columns]
                    if all(k in t.columns for k in SPOTPY_ORDER):
                        rows.append({"site_id": f[:-4], **{k: float(t[k].iloc[0]) for k in SPOTPY_ORDER}})
                    continue
                v = np.atleast_1d(np.genfromtxt(fp, delimiter=","))
                if len(v) >= 8:
                    rows.append({"site_id": f[:-4], **dict(zip(SPOTPY_ORDER, v[:8]))})
        frames.append(pd.DataFrame(rows))
    if not frames:
        return None
    return pd.concat(frames).drop_duplicates("site_id", keep="first")


def load_meta(path, sites):
    if path:
        m = pd.read_csv(path)
        key = next(k for k in ["site_id", "paths", "site", "basin"] if k in m.columns)
        m = m.rename(columns={key: "site_id"})
    else:
        m = pd.DataFrame({"site_id": sites, "latitude": 40.0})
    if "region" not in m.columns:
        st = m["site_id"].astype(str).str.split("_").str[1].str.upper()
        m["region"] = "Other"
        for r, ss in GEO.items():
            m.loc[st.isin(ss), "region"] = r
    return m


# ----------------------------------------------------------------------------- core
def add_derived(df, meta, args):
    df = df.merge(meta[["site_id", "latitude", "region"]], on="site_id", how="left")
    df["latitude"] = df["latitude"].fillna(40.0)
    df["doy"] = df["date"].dt.dayofyear
    df["month"] = df["date"].dt.month
    df["mf_eff"] = mf_eff(df["mfmax"], df["mfmin"], df["doy"], df["latitude"])
    swe = df["pred"] if args.active_basis == "pred" else df["obs"]
    snow_on = swe > args.swe_thr
    p, t = df["precip"], df["tavg"]
    act = {
        "mfmax": snow_on, "mfmin": snow_on, "mf_eff": snow_on, "tipm": snow_on, "plwhc": snow_on,
        "scf": (p > 0) & (t <= 5), "pxtemp1": (p > 0) & (t >= -5) & (t <= 5),
        "pxtemp2": (p > 0) & (t >= -5) & (t <= 5), "uadj": snow_on & (p > 0.25 * DT),
    }
    for k, v in act.items():
        df[f"active_{k}"] = v.values
    df["snow_on"] = snow_on.values
    return df


def climate_regimes(df, args):
    djf = df[df["month"].isin([12, 1, 2])].groupby("site_id")["tavg"].mean().rename("djf_tavg")
    d = df[["site_id", "date", "obs"]].copy()
    d["wy"] = sd.water_year(d["date"])
    peak = d.groupby(["site_id", "wy"])["obs"].max().groupby("site_id").median().rename("median_peak_obs")
    s = pd.concat([djf, peak], axis=1).reset_index().rename(columns={"index": "site_id"})
    q = s["djf_tavg"].quantile([1 / 3, 2 / 3]).values
    s["regime"] = np.where(s["djf_tavg"] <= q[0], "cold", np.where(s["djf_tavg"] <= q[1], "intermediate", "warm"))
    s.loc[s["median_peak_obs"] < args.low_snow_mm, "regime"] = "low-snow"
    return s


def bounds_table(df):
    rows = []
    for p in PARAMS:
        lo, hi = LIMITS[p]
        eps = 0.01 * (hi - lo)
        v = df[p].to_numpy()
        a = df[f"active_{p}"].to_numpy(bool)
        at_lo, at_hi = v <= lo + eps, v >= hi - eps
        site_frac = (pd.DataFrame({"s": df["site_id"], "b": at_lo | at_hi, "a": a})
                     .loc[lambda x: x.a].groupby("s")["b"].mean())
        rows.append({"param": p, "lower": lo, "upper": hi,
                     "frac_at_lower_all": at_lo.mean(), "frac_at_upper_all": at_hi.mean(),
                     "frac_active": a.mean(),
                     "frac_at_lower_active": at_lo[a].mean() if a.any() else np.nan,
                     "frac_at_upper_active": at_hi[a].mean() if a.any() else np.nan,
                     "site_median_frac_bound_active": site_frac.median() if len(site_frac) else np.nan,
                     "site_p90_frac_bound_active": site_frac.quantile(0.9) if len(site_frac) else np.nan,
                     "n_sites_gt50pct_bound_active": int((site_frac > 0.5).sum())})
    return pd.DataFrame(rows)


def site_summary(df):
    rows = []
    for s, g in df.groupby("site_id"):
        rec = {"site_id": s, "region": g["region"].iloc[0], "n_days": len(g), "frac_snow_on": g["snow_on"].mean()}
        for p in PARAMS + ["mf_eff"]:
            a = g.loc[g[f"active_{p}"], p]
            rec[f"{p}_median_active"] = a.median() if len(a) else np.nan
            rec[f"{p}_iqr_active"] = (a.quantile(0.75) - a.quantile(0.25)) if len(a) else np.nan
            rec[f"{p}_cv_active"] = a.std() / abs(a.mean()) if len(a) > 1 and a.mean() != 0 else np.nan
            rec[f"{p}_median_all"] = g[p].median()
            rec[f"{p}_n_active"] = len(a)
        rows.append(rec)
    return pd.DataFrame(rows)


def compare_calibrated(df, ss, cal, meta):
    """Per-site LSTM (active-day median, IQR) vs calibrated value; MF_eff compared on the
    same snow-on days using the calibrated MFMAX/MFMIN."""
    cal = cal.copy()
    rows = []
    for s, g in df.groupby("site_id"):
        c = cal[cal.site_id == s]
        if c.empty:
            continue
        c = c.iloc[0]
        rec = {"site_id": s}
        for p in PARAMS:
            if p not in c or pd.isna(c[p]):
                continue
            a = g.loc[g[f"active_{p}"], p]
            rec[f"{p}_cal"] = c[p]
            rec[f"{p}_lstm_med"] = a.median() if len(a) else np.nan
            rec[f"{p}_lstm_q25"] = a.quantile(0.25) if len(a) else np.nan
            rec[f"{p}_lstm_q75"] = a.quantile(0.75) if len(a) else np.nan
        if "mfmax" in c and "mfmin" in c:
            on = g[g["active_mf_eff"]]
            if len(on):
                mcal = mf_eff(c["mfmax"], c["mfmin"], on["doy"], on["latitude"])
                rec["mf_eff_cal"] = float(np.mean(mcal))
                rec["mf_eff_lstm_med"] = float(on["mf_eff"].median())
                rec["mf_eff_lstm_q25"] = float(on["mf_eff"].quantile(0.25))
                rec["mf_eff_lstm_q75"] = float(on["mf_eff"].quantile(0.75))
                rec["mf_eff_lstm_mean"] = float(on["mf_eff"].mean())
                rec["mf_eff_ratio_mean"] = float(np.mean(on["mf_eff"].to_numpy() / mcal))
        rows.append(rec)
    comp = pd.DataFrame(rows)
    from scipy import stats
    st = []
    for p in PARAMS + ["mf_eff"]:
        if f"{p}_cal" not in comp:
            continue
        ok = comp[[f"{p}_cal", f"{p}_lstm_med", f"{p}_lstm_q25", f"{p}_lstm_q75"]].dropna()
        if len(ok) < 3:
            continue
        rho = stats.spearmanr(ok[f"{p}_cal"], ok[f"{p}_lstm_med"])
        st.append({"param": p, "n_sites": len(ok), "spearman_r": rho[0], "spearman_p": rho[1],
                   "median_diff_lstm_minus_cal": float((ok[f"{p}_lstm_med"] - ok[f"{p}_cal"]).median()),
                   "frac_cal_within_lstm_iqr": float(((ok[f"{p}_cal"] >= ok[f"{p}_lstm_q25"]) &
                                                      (ok[f"{p}_cal"] <= ok[f"{p}_lstm_q75"])).mean()),
                   "median_cal": float(ok[f"{p}_cal"].median()),
                   "median_lstm": float(ok[f"{p}_lstm_med"].median())})
    return comp, pd.DataFrame(st)


def correlations(df, max_rows=500_000, seed=0):
    cols = PARAMS + ["mf_eff"]
    on = df[df["snow_on"]]
    if len(on) > max_rows:
        on = on.sample(max_rows, random_state=seed)
    pooled = on[cols].corr(method="spearman")
    mats = []
    for _, g in df[df["snow_on"]].groupby("site_id"):
        if len(g) > 30:
            mats.append(g[cols].corr(method="spearman").to_numpy())
    med = pd.DataFrame(np.nanmedian(np.stack(mats), axis=0), index=cols, columns=cols) if mats else pooled * np.nan
    return pooled, med


def mf_monthly(df, cal):
    on = df[df["snow_on"]]
    out = on.groupby(["site_id", "month"])["mf_eff"].median().rename("mf_eff_lstm").reset_index()
    if cal is not None and {"mfmax", "mfmin"} <= set(cal.columns):
        tmp = on[["site_id", "month", "doy", "latitude"]].merge(cal[["site_id", "mfmax", "mfmin"]], on="site_id")
        tmp["mf_eff_cal"] = mf_eff(tmp["mfmax"], tmp["mfmin"], tmp["doy"], tmp["latitude"])
        out = out.merge(tmp.groupby(["site_id", "month"])["mf_eff_cal"].median().reset_index(),
                        on=["site_id", "month"], how="left")
    raw = df.groupby(["site_id", "month"])["mfmax"].median().rename("mfmax_all_days").reset_index()
    raw2 = on.groupby(["site_id", "month"])["mfmax"].median().rename("mfmax_snow_on").reset_index()
    return out.merge(raw, on=["site_id", "month"], how="outer").merge(raw2, on=["site_id", "month"], how="left")


def pick_representative(reg, n=4):
    """One site per regime: cold (highest peak), intermediate (median peak), warm (highest
    peak, i.e. maritime deep snow), low-snow (median peak); falls back to peak quantiles."""
    picks = []
    for regime, how in [("cold", "max"), ("intermediate", "median"), ("warm", "max"), ("low-snow", "median")]:
        g = reg[reg.regime == regime].dropna(subset=["median_peak_obs"]).sort_values("median_peak_obs")
        if g.empty:
            continue
        r = g.iloc[-1] if how == "max" else g.iloc[len(g) // 2]
        picks.append({"site_id": r.site_id, "regime": regime, "djf_tavg": r.djf_tavg,
                      "median_peak_obs": r.median_peak_obs})
    if len(picks) < n:
        rest = reg[~reg.site_id.isin([p["site_id"] for p in picks])].sort_values("median_peak_obs")
        for q in np.linspace(0.1, 0.9, n - len(picks)):
            r = rest.iloc[int(q * (len(rest) - 1))]
            picks.append({"site_id": r.site_id, "regime": r.regime, "djf_tavg": r.djf_tavg,
                          "median_peak_obs": r.median_peak_obs})
    return pd.DataFrame(picks[:n])


# ----------------------------------------------------------------------------- figures
def fig_representative(df, reps, cal, out, wy_choice):
    import matplotlib.pyplot as plt

    series = []
    n = len(reps)
    fig, axes = plt.subplots(6, n, figsize=(3.6 * n, 12), sharex="col", squeeze=False)
    for j, (_, r) in enumerate(reps.iterrows()):
        g = df[df.site_id == r.site_id].copy()
        g["wy"] = sd.water_year(g["date"])
        if wy_choice == "median":
            pk = g.groupby("wy")["obs"].max()
            pk = pk[g.groupby("wy").size() >= 300] if (g.groupby("wy").size() >= 300).any() else pk
            wy = (pk - pk.median()).abs().idxmin()
        else:
            wy = int(wy_choice)
        g = g[g.wy == wy].sort_values("date")
        series.append(g.assign(regime=r.regime))
        x = g["date"]
        ax = axes[0, j]
        ax.plot(x, g["obs"], "k", lw=1.2, label="obs")
        ax.plot(x, g["pred"], color="C0", lw=1.2, label="hybrid")
        ax2 = ax.twinx()
        ax2.bar(x, g["precip"], color="0.7", width=1.0, alpha=0.6)
        ax2.invert_yaxis()
        ax2.set_yticks([])
        ax.set_title(f"{r.site_id}\n{r.regime}, WY{wy}", fontsize=9)
        if j == 0:
            ax.set_ylabel("SWE (mm)")
            ax.legend(frameon=False, fontsize=7)
        inactive = ~g["snow_on"].to_numpy()

        def shade(a):
            a.fill_between(x, 0, 1, where=inactive, transform=a.get_xaxis_transform(), color="0.92", lw=0)

        ax = axes[1, j]
        shade(ax)
        ax.plot(x, g["mf_eff"], color="C3", lw=1, label="LSTM")
        c = cal[cal.site_id == r.site_id] if cal is not None else pd.DataFrame()
        if not c.empty and {"mfmax", "mfmin"} <= set(c.columns):
            ax.plot(x, mf_eff(c.mfmax.iloc[0], c.mfmin.iloc[0], g["doy"], g["latitude"]), "k--", lw=1, label="calibrated")
        if j == 0:
            ax.set_ylabel("MF$_\\mathrm{eff}$ (mm/C/d)")
            ax.legend(frameon=False, fontsize=7)
        ax = axes[2, j]
        shade(ax)
        ax.plot(x, g["mfmax"], color="C1", lw=1, label="MFMAX")
        ax.plot(x, g["mfmin"], color="C2", lw=1, label="MFMIN")
        if j == 0:
            ax.set_ylabel("mm/C/6h")
            ax.legend(frameon=False, fontsize=7)
        ax = axes[3, j]
        ax.plot(x, g["scf"], color="C4", lw=1)
        pd_ = g["active_scf"].to_numpy()
        ax.scatter(x[pd_], g["scf"][pd_], s=4, color="C4")
        if not c.empty and "scf" in c:
            ax.axhline(c.scf.iloc[0], color="k", ls="--", lw=0.8)
        if j == 0:
            ax.set_ylabel("SCF (-)")
        ax = axes[4, j]
        for p, col in [("pxtemp1", "C0"), ("pxtemp2", "C3")]:
            ax.plot(x, g[p], color=col, lw=0.8, alpha=0.6, label=LABEL[p])
            a = g[f"active_{p}"].to_numpy()
            ax.scatter(x[a], g[p][a], s=5, color=col)
            if not c.empty and p in c:
                ax.axhline(c[p].iloc[0], color=col, ls="--", lw=0.8)
        if j == 0:
            ax.set_ylabel("C")
            ax.legend(frameon=False, fontsize=7)
        ax = axes[5, j]
        shade(ax)
        for p, col in [("tipm", "C5"), ("plwhc", "C6"), ("uadj", "C7")]:
            lo, hi = LIMITS[p]
            ax.plot(x, (g[p] - lo) / (hi - lo), color=col, lw=1, label=LABEL[p])
        ax.set_ylim(-0.05, 1.05)
        if j == 0:
            ax.set_ylabel("fraction of range")
            ax.legend(frameon=False, fontsize=7)
        for a in axes[:, j]:
            a.tick_params(labelsize=7)
    fig.text(0.5, 0.005, "grey shading: no simulated snow on ground (melt parameters inactive); "
             "dots: precipitation days on which SCF / PXTEMP are active; dashed: calibrated SNOW-17",
             ha="center", fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(out, "fig_representative_sites.png"), dpi=300)
    plt.close(fig)
    return pd.concat(series) if series else pd.DataFrame()


def fig_mf_seasonal(mfm, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for col, lab, c in [("mf_eff_lstm", "LSTM MF$_\\mathrm{eff}$ (snow-on days)", "C3"),
                        ("mf_eff_cal", "calibrated MF$_\\mathrm{eff}$ (same days)", "k")]:
        if col in mfm:
            q = mfm.groupby("month")[col].quantile([0.25, 0.5, 0.75]).unstack()
            axes[0].plot(q.index, q[0.5], color=c, marker="o", label=lab)
            axes[0].fill_between(q.index, q[0.25], q[0.75], color=c, alpha=0.15)
    axes[0].set_xlabel("month")
    axes[0].set_ylabel("mm C$^{-1}$ d$^{-1}$")
    axes[0].legend(frameon=False, fontsize=7)
    for col, lab, c in [("mfmax_all_days", "MFMAX, all days", "0.5"), ("mfmax_snow_on", "MFMAX, snow-on days", "C1")]:
        q = mfm.groupby("month")[col].quantile([0.25, 0.5, 0.75]).unstack()
        axes[1].plot(q.index, q[0.5], color=c, marker="o", label=lab)
        axes[1].fill_between(q.index, q[0.25], q[0.75], color=c, alpha=0.15)
    axes[1].axhline(LIMITS["mfmax"][1], color="k", ls=":", lw=0.8)
    axes[1].axhline(LIMITS["mfmax"][0], color="k", ls=":", lw=0.8)
    axes[1].set_xlabel("month")
    axes[1].set_ylabel("MFMAX (mm C$^{-1}$ 6h$^{-1}$)")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_mf_eff_seasonal.png"), dpi=300)
    plt.close(fig)


def fig_vs_cal(comp, st, out):
    import matplotlib.pyplot as plt

    ps = [p for p in PARAMS + ["mf_eff"] if f"{p}_cal" in comp]
    fig, axes = plt.subplots(3, 3, figsize=(10, 9))
    for ax, p in zip(axes.flat, ps):
        ok = comp[[f"{p}_cal", f"{p}_lstm_med", f"{p}_lstm_q25", f"{p}_lstm_q75"]].dropna()
        ax.errorbar(ok[f"{p}_cal"], ok[f"{p}_lstm_med"],
                    yerr=[ok[f"{p}_lstm_med"] - ok[f"{p}_lstm_q25"], ok[f"{p}_lstm_q75"] - ok[f"{p}_lstm_med"]],
                    fmt="o", ms=2, lw=0.3, alpha=0.5)
        lim = LIMITS.get(p, (min(ok.min()), max(ok.max())))
        ax.plot(lim, lim, "k--", lw=0.8)
        r = st[st.param == p]
        ttl = LABEL[p] + (f"  ($\\rho$={r.spearman_r.iloc[0]:.2f}, n={int(r.n_sites.iloc[0])})" if len(r) else "")
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("calibrated", fontsize=8)
        ax.set_ylabel("LSTM (active-day median, IQR)", fontsize=8)
    for ax in list(axes.flat)[len(ps):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_param_vs_calibrated.png"), dpi=300)
    plt.close(fig)


def fig_corr(pooled, med, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, m, t in [(axes[0], pooled, "pooled (snow-on days)"), (axes[1], med, "median of per-site")]:
        im = ax.imshow(m.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
        labs = [LABEL[c] for c in m.columns]
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels(labs, rotation=60, fontsize=7)
        ax.set_yticks(range(len(labs)))
        ax.set_yticklabels(labs, fontsize=7)
        for i in range(len(labs)):
            for j in range(len(labs)):
                v = m.to_numpy()[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5)
        ax.set_title("Spearman, " + t, fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(os.path.join(out, "fig_param_corr.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_by_group(ss, out, group_col):
    import matplotlib.pyplot as plt

    ps = PARAMS + ["mf_eff"]
    groups = sorted(ss[group_col].dropna().unique())
    fig, axes = plt.subplots(3, 3, figsize=(11, 9))
    for ax, p in zip(axes.flat, ps):
        data = [ss.loc[ss[group_col] == g, f"{p}_median_active"].dropna() for g in groups]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(groups) + 1))
        ax.set_xticklabels([str(g)[:12] for g in groups], rotation=30, fontsize=7)
        ax.set_title(LABEL[p] + " (site medians, active days)", fontsize=8)
        if p in LIMITS:
            for v in LIMITS[p]:
                ax.axhline(v, color="k", ls=":", lw=0.7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"fig_param_by_{group_col}.png"), dpi=300)
    plt.close(fig)


def fig_bounds(bt, out):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3))
    x = np.arange(len(bt))
    ax.bar(x - 0.2, bt.frac_at_lower_active + bt.frac_at_upper_active, 0.4, label="active days")
    ax.bar(x + 0.2, bt.frac_at_lower_all + bt.frac_at_upper_all, 0.4, label="all days", color="0.6")
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[p] for p in bt.param], fontsize=8)
    ax.set_ylabel("fraction within 1% of a bound")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_bounds.png"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--calibrated-csv", default=None)
    ap.add_argument("--calibrated-dir", default=None)
    ap.add_argument("--site-meta", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sites", nargs="*", default=None, help="representative sites (default: auto, one per regime)")
    ap.add_argument("--n-rep", type=int, default=4)
    ap.add_argument("--wy", default="median", help="water year to plot, or 'median' (year with median peak)")
    ap.add_argument("--swe-thr", type=float, default=1.0)
    ap.add_argument("--active-basis", choices=["pred", "obs"], default="pred")
    ap.add_argument("--low-snow-mm", type=float, default=100.0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")

    df = sd.load_predictions(args.pred)
    missing = [c for c in PARAMS + ["precip", "tavg"] if c not in df.columns]
    if missing:
        raise SystemExit(f"prediction file lacks columns {missing}")
    meta = load_meta(args.site_meta, df.site_id.unique())
    cal = load_calibrated(args.calibrated_csv, args.calibrated_dir)
    df = add_derived(df, meta, args)
    reg = climate_regimes(df, args)
    df = df.merge(reg[["site_id", "regime"]], on="site_id", how="left")

    bt = bounds_table(df)
    bt.to_csv(os.path.join(args.out_dir, "param_bounds.csv"), index=False)
    fig_bounds(bt, args.out_dir)

    ss = site_summary(df).merge(reg, on="site_id", how="left")
    ss.to_csv(os.path.join(args.out_dir, "param_site_summary.csv"), index=False)
    grp_rows = []
    for gcol in ["region", "regime"]:
        for gv, g in ss.groupby(gcol):
            for p in PARAMS + ["mf_eff"]:
                v = g[f"{p}_median_active"].dropna()
                grp_rows.append({"group_type": gcol, "group": gv, "param": p, "n_sites": len(v),
                                 "median_of_site_medians": v.median(),
                                 "iqr_across_sites": v.quantile(0.75) - v.quantile(0.25),
                                 "median_within_site_iqr": g[f"{p}_iqr_active"].median(),
                                 "median_within_site_cv": g[f"{p}_cv_active"].median()})
        fig_by_group(ss, args.out_dir, gcol)
    pd.DataFrame(grp_rows).to_csv(os.path.join(args.out_dir, "param_by_group.csv"), index=False)

    pooled, med = correlations(df)
    pooled.to_csv(os.path.join(args.out_dir, "param_corr_pooled.csv"))
    med.to_csv(os.path.join(args.out_dir, "param_corr_site_median.csv"))
    fig_corr(pooled, med, args.out_dir)

    mfm = mf_monthly(df, cal)
    mfm.to_csv(os.path.join(args.out_dir, "mf_eff_monthly.csv"), index=False)
    fig_mf_seasonal(mfm, args.out_dir)

    if cal is not None:
        comp, st = compare_calibrated(df, ss, cal, meta)
        comp.to_csv(os.path.join(args.out_dir, "param_vs_calibrated.csv"), index=False)
        st.to_csv(os.path.join(args.out_dir, "param_vs_calibrated_stats.csv"), index=False)
        fig_vs_cal(comp, st, args.out_dir)
        print(st.to_string(index=False))
    else:
        print("no calibrated parameters given: skipping per-site comparison")

    if args.sites:
        reps = reg[reg.site_id.isin(args.sites)].copy()
    else:
        reps = pick_representative(reg, args.n_rep)
    reps.to_csv(os.path.join(args.out_dir, "representative_sites.csv"), index=False)
    ser = fig_representative(df, reps, cal, args.out_dir, args.wy)
    keep = ["site_id", "regime", "date", "obs", "pred", "precip", "tavg", "mf_eff", "snow_on"] + PARAMS
    if len(ser):
        ser[keep].to_csv(os.path.join(args.out_dir, "representative_series.csv"), index=False)
    print(bt.to_string(index=False))


if __name__ == "__main__":
    main()
