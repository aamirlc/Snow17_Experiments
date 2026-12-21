"""Hidden-size sensitivity (h in {32, 64, 128}) scored on the VALIDATION set only.

Reviewer concern addressed (round 2, comment 6): the reported sweep (RMSE 4615/4772/4691)
did not state the model, experiment, data split, units, aggregation or number of seeds,
and hyper-parameters must be selected on validation, not test, data.

Protocol implemented here
* For each experiment (exp2 = regional temporal; exp3 = cluster spatial holdout; optionally
  geo = S6 folds), each model (hybrid, baseline) and each h, train with ``--skip-test``
  (the test datasets are never constructed) for each seed.
* Score = RMSE in mm of daily SWE on the validation set (exp2: validation period of all
  sites; exp3/geo: validation sites of each fold), computed after de-duplicating
  overlapping prediction windows (mean per site-date), pooled over all validation
  site-days; for spatial experiments folds are pooled as
  sqrt(sum_k n_k RMSE_k^2 / sum_k n_k). Median per-site validation KGE is also reported.
  Note: the same validation set is used for early stopping (standard practice).
* Report mean +- sd over seeds per (experiment, model, h).

Outputs: ``<out>/hidden_sweep_runs.csv``, ``<out>/hidden_sweep_summary.csv``,
``<out>/hidden_sweep_summary.tex``, ``<out>/hidden_sweep.png``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def collect(run_dir):
    """Pool validation RMSE (mm) over folds of one run."""
    sums = []
    for p in sorted(glob.glob(os.path.join(run_dir, "*_summary.json"))):
        with open(p) as fh:
            sums.append(json.load(fh)["val"])
    if not sums:
        return None
    n = np.array([s["n_days"] for s in sums], float)
    r = np.array([s["rmse_mm_pooled"] for s in sums], float)
    return {"val_rmse_mm": float(np.sqrt(np.sum(n * r ** 2) / n.sum())),
            "val_median_KGE_mean_over_folds": float(np.mean([s["median_KGE"] for s in sums])),
            "val_n_site_days": int(n.sum()), "n_folds": len(sums)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", nargs="+", default=["exp2", "exp3"], choices=["exp2", "exp3", "geo"])
    ap.add_argument("--models", nargs="+", default=["hybrid", "baseline"])
    ap.add_argument("--hidden-sizes", type=int, nargs="+", default=[32, 64, 128])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 142, 242])
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--metadata-csv", required=True)
    ap.add_argument("--sites-csv", required=True)
    ap.add_argument("--fold-csv-exp3", default=None)
    ap.add_argument("--fold-csv-geo", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--extra", default="", help="extra args for every run, e.g. '--skip-site-filter'")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rows = []
    for exp in args.experiments:
        for model in args.models:
            for h in args.hidden_sizes:
                for seed in args.seeds:
                    name = f"sweep_{exp}_{model}_h{h}_seed{seed}"
                    rd = os.path.join(args.out_dir, name)
                    if exp == "exp2":
                        cmd = [sys.executable, os.path.join(HERE, "temporal_regional.py")]
                    else:
                        fold_csv = args.fold_csv_exp3 if exp == "exp3" else args.fold_csv_geo
                        if not fold_csv:
                            raise SystemExit(f"--fold-csv-{exp} required")
                        cmd = [sys.executable, os.path.join(HERE, "spatial_holdout.py"), "--fold-csv", fold_csv,
                               "--fold-source", "cluster" if exp == "exp3" else "geographic"]
                        if exp == "geo":
                            cmd += ["--epochs", "20", "--patience", "6"]
                    cmd += ["--model", model, "--hidden-size", str(h), "--seed", str(seed), "--skip-test",
                            "--data-path", args.data_path, "--metadata-csv", args.metadata_csv,
                            "--sites-csv", args.sites_csv, "--out-dir", args.out_dir, "--run-name", name,
                            "--device", args.device] + args.extra.split()
                    done = bool(glob.glob(os.path.join(rd, "*_summary.json")))
                    if not done and not args.aggregate_only:
                        print(" ".join(cmd), flush=True)
                        if not args.dry_run:
                            subprocess.run(cmd, check=True)
                    r = collect(rd)
                    if r:
                        rows.append({"experiment": exp, "model": model, "hidden_size": h, "seed": seed, **r})
    if not rows:
        print("no results yet")
        return
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(args.out_dir, "hidden_sweep_runs.csv"), index=False)
    agg = runs.groupby(["experiment", "model", "hidden_size"]).agg(
        val_rmse_mm_mean=("val_rmse_mm", "mean"), val_rmse_mm_sd=("val_rmse_mm", "std"),
        val_kge_mean=("val_median_KGE_mean_over_folds", "mean"), n_seeds=("seed", "nunique"),
        val_n_site_days=("val_n_site_days", "first")).reset_index()
    agg["selected"] = False
    for _, g in agg.groupby(["experiment", "model"]):
        agg.loc[g["val_rmse_mm_mean"].idxmin(), "selected"] = True
    agg.to_csv(os.path.join(args.out_dir, "hidden_sweep_summary.csv"), index=False)

    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Experiment & Model & $h$ & Val.\ RMSE (mm) & Val.\ median KGE & $n_\mathrm{seeds}$ \\", r"\midrule"]
    for _, r in agg.iterrows():
        sd = 0.0 if pd.isna(r.val_rmse_mm_sd) else r.val_rmse_mm_sd
        rm = f"{r.val_rmse_mm_mean:.2f} $\\pm$ {sd:.2f}"
        if r.selected:
            rm = r"\textbf{" + rm + "}"
        lines.append(f"{r.experiment} & {r.model} & {int(r.hidden_size)} & {rm} & {r.val_kge_mean:.3f} & {int(r.n_seeds)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(args.out_dir, "hidden_sweep_summary.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        exps = list(agg["experiment"].unique())
        fig, axes = plt.subplots(1, len(exps), figsize=(4 * len(exps), 3.2), squeeze=False)
        for ax, e in zip(axes[0], exps):
            for m, g in agg[agg.experiment == e].groupby("model"):
                ax.errorbar(g.hidden_size, g.val_rmse_mm_mean, yerr=g.val_rmse_mm_sd.fillna(0), marker="o",
                            capsize=3, label=m)
            ax.set_xscale("log", base=2)
            ax.set_xticks(args.hidden_sizes)
            ax.set_xticklabels(args.hidden_sizes)
            ax.set_xlabel("hidden size h")
            ax.set_ylabel("validation RMSE (mm)")
            ax.set_title(e)
            ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "hidden_sweep.png"), dpi=200)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
