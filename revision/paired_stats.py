"""Paired statistical comparison of two models (e.g. hybrid vs baseline LSTM, or hybrid vs
site-wise calibrated SNOW-17) on per-site SWE diagnostics.

Reviewer concern addressed (round 2, comment 4): use a paired procedure (Wilcoxon
signed-rank and/or site-block bootstrap), state the unit of analysis, the number of sites
and site-years, effect sizes with confidence intervals and the multiple-comparison
correction, and report every diagnostic that was tested (peak magnitude too).

Procedure
1. Inputs are daily long tables (site_id, date, obs, pred) for model A and model B -- raw
   window-level files are fine: duplicate (site_id, date) rows from overlapping prediction
   windows (stride < pred_length) are consolidated by averaging (see swe_diagnostics.py).
   The two models are inner-joined on (site_id, date) so both are evaluated on exactly the
   same days; obs must agree (checked).
2. Per site-water-year diagnostics (swe_diagnostics.site_year_table): peak SWE magnitude
   error (mm), peak timing error (d), melt-out duration error (d) at 1/5/10/15 mm.
3. Unit of analysis = SITE. For each site, the per-year values are aggregated by the
   MEDIAN over water years. Two versions per diagnostic:
     signed   : median over years of the signed error (tests systematic bias difference)
     absolute : median over years of |error|        (tests accuracy difference)
   KGE and NSE are per-site values from the full daily test series.
4. Paired difference per site d_i = A_i - B_i (for |error|: negative = A more accurate;
   for KGE/NSE: positive = A better).
5. Tests/effect sizes per diagnostic: Wilcoxon signed-rank (two-sided, zero differences
   dropped -- 'wilcox'), median paired difference with a site-block bootstrap 95 %
   percentile CI (sites resampled with replacement, ``--n-boot`` replicates; optionally
   ``--bootstrap hierarchical``: sites, then water years within site), Hodges-Lehmann
   estimator (median of Walsh averages), share of sites where A is better.
6. Holm-Bonferroni correction across all diagnostics in the table (family = all rows).
Outputs: ``<out>/<prefix>_paired_stats.csv``, ``<out>/<prefix>_paired_stats.tex``,
``<out>/<prefix>_site_year_<A|B>.csv``, ``<out>/<prefix>_site_level.csv``.

Usage
  python paired_stats.py --a hybrid/all_predictions_raw.csv.gz --b baseline/all_predictions_raw.csv.gz \
      --label-a Hybrid --label-b LSTM --out-dir stats --prefix exp3
or, with pre-computed per-site-year diagnostics (columns site_id, wy, peak_mag_err, ...):
  python paired_stats.py --diag-a a.csv --diag-b b.csv [--site-metrics-a ... --site-metrics-b ...]
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

import swe_diagnostics as sd

UNITS = {"peak_mag_err": "mm", "peak_timing_err": "d", "KGE": "-", "NSE": "-"}
LABELS = {"peak_mag_err": "Peak SWE magnitude error", "peak_timing_err": "Peak timing error",
          "KGE": "KGE", "NSE": "NSE"}


def hodges_lehmann(d: np.ndarray) -> float:
    d = np.asarray(d, float)
    n = len(d)
    if n == 0:
        return np.nan
    if n > 5000:  # memory guard: random subsample of Walsh averages
        rng = np.random.default_rng(0)
        i = rng.integers(0, n, 2_000_000)
        j = rng.integers(0, n, 2_000_000)
        return float(np.median((d[i] + d[j]) / 2))
    i, j = np.triu_indices(n)
    return float(np.median((d[i] + d[j]) / 2.0))


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    adj = np.empty(m)
    run = 0.0
    for r, k in enumerate(order):
        run = max(run, (m - r) * pv[k])
        adj[k] = min(run, 1.0)
    out[ok] = adj
    return out


def boot_ci_site(d: np.ndarray, n_boot: int, rng) -> tuple:
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    meds = np.median(d[idx], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def boot_ci_hier(years_a: dict, years_b: dict, sites: list, n_boot: int, rng, absolute: bool) -> tuple:
    """Two-stage bootstrap: resample sites, then water years within each site (paired years)."""
    meds = np.empty(n_boot)
    arrs = []
    for s in sites:
        a, b = years_a[s], years_b[s]
        if absolute:
            a, b = np.abs(a), np.abs(b)
        arrs.append((a, b))
    n = len(arrs)
    for k in range(n_boot):
        pick = rng.integers(0, n, n)
        dd = np.empty(n)
        for t, s in enumerate(pick):
            a, b = arrs[s]
            j = rng.integers(0, len(a), len(a))
            dd[t] = np.median(a[j]) - np.median(b[j])
        meds[k] = np.median(dd)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def compare(name, unit, a, b, higher_better, n_site_years, n_boot, rng, hier=None):
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    d = a - b
    rec = {"diagnostic": name, "unit": unit, "n_sites": int(m.sum()), "n_site_years": n_site_years,
           "median_A": float(np.median(a)) if len(a) else np.nan,
           "median_B": float(np.median(b)) if len(b) else np.nan,
           "median_diff": float(np.median(d)) if len(d) else np.nan}
    if len(d) >= 2:
        rec["ci_lo"], rec["ci_hi"] = hier() if hier else boot_ci_site(d, n_boot, rng)
        rec["hodges_lehmann"] = hodges_lehmann(d)
        if np.all(d == 0):
            rec["W"], rec["p"] = np.nan, 1.0
        else:
            w = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
            rec["W"], rec["p"] = float(w.statistic), float(w.pvalue)
        better = (d > 0) if higher_better else (d < 0)
        rec["frac_sites_A_better"] = float(np.mean(better))
    return rec


def build_tables(da: pd.DataFrame, db: pd.DataFrame, args):
    j = da.merge(db, on=["site_id", "date"], suffixes=("_A", "_B"))
    if len(j) == 0:
        raise SystemExit("no overlapping (site_id, date) between A and B")
    mism = np.nanmax(np.abs(j["obs_A"] - j["obs_B"]))
    if mism > args.obs_tol:
        print(f"WARNING: observations differ between files by up to {mism:.3f} mm; using A's obs")
    j["obs"] = j["obs_A"]
    print(f"joined: {j.site_id.nunique()} sites, {len(j)} site-days "
          f"(A had {len(da)}, B had {len(db)})")
    ya = sd.site_year_table(j.rename(columns={"pred_A": "pred"}), min_days=args.min_days,
                            min_peak_obs=args.min_peak_obs, thresholds=args.thresholds)
    yb = sd.site_year_table(j.rename(columns={"pred_B": "pred"}), min_days=args.min_days,
                            min_peak_obs=args.min_peak_obs, thresholds=args.thresholds)
    sa = sd.site_metric_table(j.rename(columns={"pred_A": "pred"}))
    sb = sd.site_metric_table(j.rename(columns={"pred_B": "pred"}))
    return ya, yb, sa, sb


def run(ya, yb, sa, sb, args):
    rng = np.random.default_rng(args.seed)
    diag = ["peak_mag_err", "peak_timing_err"] + [f"melt_dur_err_{c:g}mm" for c in args.thresholds]
    yy = ya.merge(yb, on=["site_id", "wy"], suffixes=("_A", "_B"))
    rows, site_level = [], {"site_id": sorted(yy.site_id.unique())}
    for dg in diag:
        sub = yy[["site_id", "wy", dg + "_A", dg + "_B"]].dropna()
        n_sy = len(sub)
        years_a = {s: g[dg + "_A"].to_numpy() for s, g in sub.groupby("site_id")}
        years_b = {s: g[dg + "_B"].to_numpy() for s, g in sub.groupby("site_id")}
        sites = sorted(years_a)
        for absolute in [False, True]:
            f = (lambda v: np.median(np.abs(v))) if absolute else np.median
            a = np.array([f(years_a[s]) for s in sites])
            b = np.array([f(years_b[s]) for s in sites])
            base = dg if dg in UNITS else dg.replace("melt_dur_err_", "melt-out duration error ")
            name = ("|" + LABELS.get(dg, base) + "|") if absolute else LABELS.get(dg, base)
            unit = UNITS.get(dg, "d")
            hier = None
            if args.bootstrap == "hierarchical":
                hier = (lambda ab=absolute: boot_ci_hier(years_a, years_b, sites, args.n_boot, rng, ab))
            rec = compare(name, unit, a, b, False, n_sy, args.n_boot, rng, hier)
            rec["kind"] = "absolute" if absolute else "signed"
            rec["key"] = dg
            if not absolute:  # signed: 'better' = closer to zero is not defined by sign
                rec["frac_sites_A_better"] = float(np.mean(np.abs(a) < np.abs(b))) if len(a) else np.nan
            rows.append(rec)
            col = f"{dg}{'_abs' if absolute else ''}"
            site_level[col + "_A"] = pd.Series(dict(zip(sites, a)))
            site_level[col + "_B"] = pd.Series(dict(zip(sites, b)))
    sm = sa.merge(sb, on="site_id", suffixes=("_A", "_B"))
    for met in ["KGE", "NSE"]:
        rec = compare(met, "-", sm[met + "_A"].to_numpy(), sm[met + "_B"].to_numpy(), True,
                      np.nan, args.n_boot, rng)
        rec["kind"] = "site"
        rec["key"] = met
        rows.append(rec)
    res = pd.DataFrame(rows)
    res["p_holm"] = holm(res["p"].to_numpy())
    sl = pd.DataFrame({k: v for k, v in site_level.items() if k != "site_id"})
    sl.index.name = "site_id"
    sl = sl.reset_index().merge(sm, on="site_id", how="outer")
    return res, sl


def fmt_p(p):
    if not np.isfinite(p):
        return "--"
    return r"$<$0.001" if p < 1e-3 else f"{p:.3f}"


def to_latex(res: pd.DataFrame, la: str, lb: str, caption: str) -> str:
    L = [r"\begin{table}[htbp]", r"\centering", r"\caption{" + caption + "}", r"\small",
         r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         rf"Diagnostic & $n_\mathrm{{sites}}$ & $n_\mathrm{{site\text{{-}}yr}}$ & Median {la} & Median {lb} & "
         rf"Median diff.\ [95\% CI] & HL & $p_\mathrm{{Holm}}$ \\", r"\midrule"]
    for _, r in res.iterrows():
        nsy = "--" if not np.isfinite(r.get("n_site_years", np.nan)) else f"{int(r['n_site_years'])}"
        dec = 3 if r["unit"] == "-" else 1
        f = f"{{:.{dec}f}}"
        ci = f"{f.format(r['median_diff'])} [{f.format(r.get('ci_lo', np.nan))}, {f.format(r.get('ci_hi', np.nan))}]"
        name = r["diagnostic"].replace("|", r"$|$") + (f" ({r['unit']})" if r["unit"] != "-" else "")
        L.append(f"{name} & {r['n_sites']} & {nsy} & {f.format(r['median_A'])} & {f.format(r['median_B'])} & "
                 f"{ci} & {f.format(r.get('hodges_lehmann', np.nan))} & {fmt_p(r['p_holm'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", help="predictions of model A (long: site_id,date,obs,pred)")
    ap.add_argument("--b", help="predictions of model B")
    ap.add_argument("--diag-a", help="pre-computed site-year diagnostics A (instead of --a)")
    ap.add_argument("--diag-b")
    ap.add_argument("--site-metrics-a", help="per-site KGE/NSE A (with --diag-a)")
    ap.add_argument("--site-metrics-b")
    ap.add_argument("--label-a", default="Hybrid")
    ap.add_argument("--label-b", default="LSTM")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="paired")
    ap.add_argument("--thresholds", type=float, nargs="+", default=list(sd.THRESHOLDS))
    ap.add_argument("--min-days", type=int, default=200)
    ap.add_argument("--min-peak-obs", type=float, default=10.0)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--bootstrap", choices=["site", "hierarchical"], default="site")
    ap.add_argument("--obs-tol", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--caption", default=None)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    pre = os.path.join(args.out_dir, args.prefix)

    if args.a and args.b:
        da, db = sd.load_predictions(args.a), sd.load_predictions(args.b)
        ya, yb, sa, sb = build_tables(da[["site_id", "date", "obs", "pred"]], db[["site_id", "date", "obs", "pred"]], args)
    elif args.diag_a and args.diag_b:
        ya, yb = pd.read_csv(args.diag_a), pd.read_csv(args.diag_b)
        if not (args.site_metrics_a and args.site_metrics_b):
            raise SystemExit("--site-metrics-a/-b required with --diag-a/-b")
        sa, sb = pd.read_csv(args.site_metrics_a), pd.read_csv(args.site_metrics_b)
    else:
        raise SystemExit("give --a/--b or --diag-a/--diag-b")
    if len(ya) == 0 or len(yb) == 0:
        raise SystemExit("no site-water-years pass --min-days/--min-peak-obs; check coverage of the test period")
    ya.to_csv(pre + "_site_year_A.csv", index=False)
    yb.to_csv(pre + "_site_year_B.csv", index=False)
    res, sl = run(ya, yb, sa, sb, args)
    sl.to_csv(pre + "_site_level.csv", index=False)
    cols = ["diagnostic", "kind", "key", "unit", "n_sites", "n_site_years", "median_A", "median_B", "median_diff",
            "ci_lo", "ci_hi", "hodges_lehmann", "W", "p", "p_holm", "frac_sites_A_better"]
    res = res[[c for c in cols if c in res.columns]]
    res.to_csv(pre + "_paired_stats.csv", index=False)
    cap = args.caption or (
        f"Paired comparison of {args.label_a} (A) and {args.label_b} (B). Unit of analysis: site "
        f"(per-site median over water years; KGE/NSE from the full daily test series). Differences are A$-$B; "
        f"95\\% CIs from a {args.bootstrap}-block bootstrap ({args.n_boot} replicates) of the median paired "
        f"difference; HL = Hodges--Lehmann estimator; $p$ from two-sided Wilcoxon signed-rank tests, "
        f"Holm-corrected across the {len(res)} rows.")
    with open(pre + "_paired_stats.tex", "w") as fh:
        fh.write(to_latex(res, args.label_a, args.label_b, cap))
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(res.to_string(index=False))


if __name__ == "__main__":
    main()
