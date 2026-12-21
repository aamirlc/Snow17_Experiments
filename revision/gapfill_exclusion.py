"""Recompute evaluation metrics after excluding gap-filled SWE target observations.

Reviewer concern addressed (round 2, minor comment on gap filling): "The inference that gap
filling has no effect because site-level KGE is uncorrelated with the fraction filled is
weak. At minimum, recompute evaluation metrics after excluding gap-filled target
observations." (Whether the quantile-regression gap filling was fitted without
test-period observations must be answered in the text; this script cannot check it.)

Inputs
* ``--pred LABEL=PATH`` (repeatable): long prediction tables (site_id, date, obs, pred);
  raw window-level files are consolidated (duplicate dates from overlapping windows are
  averaged; see swe_diagnostics.py).
* ``--mask PATH``: long table with site_id, date and a 0/1 (or bool) column
  ``--flag-col`` (default ``swe_gapfilled``) that is 1 where the observed SWE target was
  gap-filled (i.e. the raw SNOTEL WTEQ was missing before quantile-regression infilling).
  Dates absent from the mask are treated as NOT gap-filled (reported).

What is computed, per model
1. Per-site NSE, KGE, RMSE, bias on (a) all test days and (b) test days with flag == 0.
2. Per-site differences (excluded - full); summary of medians, the median/max absolute
   change, Wilcoxon signed-rank test of the per-site changes, and Spearman correlation of
   the change with the site's gap-filled fraction.
3. Water-year diagnostics (peak magnitude/timing, melt-out duration error at 5 mm) for all
   site-years vs. (a) site-years with a gap-filled observed day within +-``--diag-window``
   days of the observed peak or 5-mm melt-out removed, and (b) site-years with ANY
   gap-filled observed day removed (strict; may remove most years).
4. If >= 2 models: the between-model median paired differences (first label minus
   others) for full vs excluded, to show whether conclusions change.

Outputs (``--out-dir``): gapfill_site_metrics.csv, gapfill_summary.csv,
gapfill_summary.tex, gapfill_model_differences.csv, gapfill_diagnostics.csv.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

import swe_diagnostics as sd


def load_mask(path, flag_col):
    m = pd.read_csv(path)
    if "site_id" not in m.columns:
        for c in ["site", "basin", "basins"]:
            if c in m.columns:
                m = m.rename(columns={c: "site_id"})
    m["date"] = pd.to_datetime(m["date"]).dt.round("D")
    m["flag"] = m[flag_col].astype(float).fillna(0).astype(bool)
    return m.groupby(["site_id", "date"], as_index=False)["flag"].max()


def per_site(daily):
    full = sd.site_metric_table(daily)
    excl = sd.site_metric_table(daily[~daily["flag"]])
    frac = daily.groupby("site_id")["flag"].mean().rename("frac_gapfilled").reset_index()
    out = full.merge(excl, on="site_id", suffixes=("_full", "_excl")).merge(frac, on="site_id")
    for m in ["NSE", "KGE", "RMSE", "bias"]:
        out[f"d{m}"] = out[f"{m}_excl"] - out[f"{m}_full"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", action="append", required=True, help="LABEL=PATH (repeatable)")
    ap.add_argument("--mask", required=True)
    ap.add_argument("--flag-col", default="swe_gapfilled")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-days", type=int, default=300)
    ap.add_argument("--min-peak-obs", type=float, default=10.0)
    ap.add_argument("--diag-window", type=int, default=7,
                    help="days around observed peak / melt-out within which a gap-filled day "
                         "excludes the site-year from the diagnostics")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    mask = load_mask(args.mask, args.flag_col)

    all_sites, summ, diag_rows, dailies = [], [], [], {}
    for item in args.pred:
        label, path = item.split("=", 1)
        d = sd.load_predictions(path)[["site_id", "date", "obs", "pred"]]
        d = d.merge(mask, on=["site_id", "date"], how="left")
        n_unmatched = int(d["flag"].isna().sum())
        d["flag"] = d["flag"].fillna(False).astype(bool)
        dailies[label] = d
        ps = per_site(d)
        ps.insert(0, "model", label)
        all_sites.append(ps)
        rec = {"model": label, "n_sites": len(ps), "n_days": len(d), "n_days_gapfilled": int(d["flag"].sum()),
               "frac_days_gapfilled": float(d["flag"].mean()), "n_days_not_in_mask": n_unmatched}
        for m in ["KGE", "NSE", "RMSE", "bias"]:
            rec[f"median_{m}_full"] = float(ps[f"{m}_full"].median())
            rec[f"median_{m}_excl"] = float(ps[f"{m}_excl"].median())
            rec[f"median_abs_d{m}"] = float(ps[f"d{m}"].abs().median())
            rec[f"max_abs_d{m}"] = float(ps[f"d{m}"].abs().max())
            dd = ps[f"d{m}"].dropna()
            rec[f"wilcoxon_p_d{m}"] = float(stats.wilcoxon(dd).pvalue) if (len(dd) > 1 and (dd != 0).any()) else np.nan
            ok = ps[[f"d{m}", "frac_gapfilled"]].dropna()
            rec[f"spearman_d{m}_vs_frac"] = float(stats.spearmanr(ok.iloc[:, 0], ok.iloc[:, 1])[0]) if len(ok) > 2 else np.nan
        summ.append(rec)

        # water-year diagnostics with/without site-years containing gap-filled obs
        yt = sd.site_year_table(d, min_days=args.min_days, min_peak_obs=args.min_peak_obs, thresholds=(5,))
        d2 = d.copy()
        d2["wy"] = sd.water_year(d2["date"])
        bad = d2.groupby(["site_id", "wy"])["flag"].any().rename("has_gapfill").reset_index()
        yt = yt.merge(bad, on=["site_id", "wy"], how="left")
        # site-years with a gap-filled obs day within +-diag_window days of the observed
        # peak or the observed 5-mm melt-out (the dates that define the diagnostics)
        flagged = d[d["flag"]].groupby("site_id")["date"].apply(lambda x: x.values.astype("datetime64[D]"))
        w = np.timedelta64(args.diag_window, "D")

        def near(r):
            fd = flagged.get(r.site_id)
            if fd is None or len(fd) == 0:
                return False
            ev = [np.datetime64(r.date_peak_obs, "D")]
            if pd.notna(r.date_meltout_obs_5mm):
                ev.append(np.datetime64(r.date_meltout_obs_5mm, "D"))
            return any(np.any(np.abs(fd - e) <= w) for e in ev)

        yt["gapfill_near_event"] = yt.apply(near, axis=1) if len(yt) else []
        for subset, ysub in [("all_site_years", yt),
                             ("excl_gapfill_near_peak_or_meltout", yt[~yt["gapfill_near_event"]]),
                             ("excl_any_gapfill_in_year", yt[~yt["has_gapfill"].fillna(False)])]:
            site_med = ysub.groupby("site_id")[["peak_mag_err", "peak_timing_err", "melt_dur_err_5mm"]].median()
            diag_rows.append({"model": label, "subset": subset, "n_site_years": len(ysub),
                              "n_sites": site_med.shape[0],
                              **{f"median_{c}": float(site_med[c].median()) for c in site_med.columns}})

    sites = pd.concat(all_sites)
    sites.to_csv(os.path.join(args.out_dir, "gapfill_site_metrics.csv"), index=False)
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(args.out_dir, "gapfill_summary.csv"), index=False)
    pd.DataFrame(diag_rows).to_csv(os.path.join(args.out_dir, "gapfill_diagnostics.csv"), index=False)

    labels = list(dailies)
    if len(labels) >= 2:
        rows = []
        a = sites[sites.model == labels[0]].set_index("site_id")
        for other in labels[1:]:
            b = sites[sites.model == other].set_index("site_id")
            common = a.index.intersection(b.index)
            for m in ["KGE", "NSE", "bias"]:
                for v in ["full", "excl"]:
                    dd = (a.loc[common, f"{m}_{v}"] - b.loc[common, f"{m}_{v}"]).dropna()
                    rows.append({"A": labels[0], "B": other, "metric": m, "subset": v, "n_sites": len(dd),
                                 "median_diff_A_minus_B": float(dd.median()),
                                 "wilcoxon_p": float(stats.wilcoxon(dd).pvalue) if (dd != 0).any() else np.nan})
        pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "gapfill_model_differences.csv"), index=False)

    L = [r"\begin{tabular}{lrrcccccc}", r"\toprule",
         r"Model & $n_\mathrm{sites}$ & \% days filled & KGE$_\mathrm{all}$ & KGE$_\mathrm{excl}$ & "
         r"NSE$_\mathrm{all}$ & NSE$_\mathrm{excl}$ & Bias$_\mathrm{all}$ (mm) & Bias$_\mathrm{excl}$ (mm) \\", r"\midrule"]
    for _, r in summ.iterrows():
        L.append(f"{r.model} & {r.n_sites} & {100 * r.frac_days_gapfilled:.2f} & {r.median_KGE_full:.3f} & "
                 f"{r.median_KGE_excl:.3f} & {r.median_NSE_full:.3f} & {r.median_NSE_excl:.3f} & "
                 f"{r.median_bias_full:.1f} & {r.median_bias_excl:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(args.out_dir, "gapfill_summary.tex"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(summ.T.to_string())


if __name__ == "__main__":
    main()
