"""Run the main configurations with N random seeds and aggregate across seeds.

Reviewer concern addressed (round 2, comment 6): "The claim that multiple random seeds
gave consistent results is not supported by any results in the current Supporting
Information." Every run is fully seeded via ``rev_common.set_seed`` (python ``random``,
numpy, torch CPU/CUDA, ``cudnn.deterministic=True``, ``cudnn.benchmark=False``,
``torch.use_deterministic_algorithms(warn_only=True)``, seeded DataLoader generator and
workers). Seeds follow the existing convention 42 + 100*(run-1): 42, 142, 242, ...
Site splits/folds do NOT depend on the training seed (they come from the shared fold
tables), so seed variation reflects initialisation + batch order only.

Each (config, seed) is launched as a separate subprocess (clean CUDA state); runs whose
``*_summary.json`` already exists are skipped, so the script can be resumed.

Configs (``--configs``):
  exp2_hybrid exp2_baseline exp3_hybrid exp3_baseline geo_hybrid geo_baseline
  exp2_static_seq exp2_static_site exp2_p_tmean exp3_static_seq exp3_static_site exp3_p_tmean
  geo_static_seq geo_p_tmean

Output: ``<out>/seeds_summary_runs.csv`` (one row per config x seed x fold) and
``<out>/seeds_summary.csv`` (mean, sd, min, max across seeds of val/test median KGE, NSE,
pooled RMSE, median bias, per config), plus a LaTeX version.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

CONFIGS = {
    "exp2_hybrid": ("temporal_regional.py", ["--model", "hybrid"]),
    "exp2_baseline": ("temporal_regional.py", ["--model", "baseline"]),
    "exp3_hybrid": ("spatial_holdout.py", ["--model", "hybrid", "--fold-source", "cluster", "--exp-label", "exp3"]),
    "exp3_baseline": ("spatial_holdout.py", ["--model", "baseline", "--fold-source", "cluster", "--exp-label", "exp3"]),
    "geo_hybrid": ("hybrid_geographic_holdout.py", []),
    "geo_baseline": ("baseline_geographic_holdout.py", []),
}
for _exp in ["exp2", "exp3", "geo"]:
    for _v in ["static_seq", "static_site", "p_tmean"]:
        CONFIGS[f"{_exp}_{_v}"] = ("static_param_ablation.py", ["--experiment", _exp, "--variant", _v])


def seed_list(n, base=42, step=100):
    return [base + step * i for i in range(n)]


def summaries_for(run_dir):
    out = []
    for p in sorted(glob.glob(os.path.join(run_dir, "*_summary.json"))):
        with open(p) as fh:
            s = json.load(fh)
        row = {"fold": s.get("fold", "all"), "best_epoch": s.get("best_epoch")}
        for part in ["val", "test"]:
            for k, v in (s.get(part) or {}).items():
                row[f"{part}_{k}"] = v
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=["exp2_hybrid", "exp2_baseline", "exp3_hybrid",
                                                     "exp3_baseline", "geo_hybrid", "geo_baseline"])
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--metadata-csv", required=True)
    ap.add_argument("--sites-csv", required=True)
    ap.add_argument("--fold-csv-exp3", default=None, help="fold table for Exp 3 (cluster) folds")
    ap.add_argument("--fold-csv-geo", default=None, help="fold table for S6 geographic folds")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--extra", default="", help="extra args appended to every run (quoted string)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    seeds = args.seeds if args.seeds else seed_list(args.n_seeds)
    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    for cfg in args.configs:
        script, cargs = CONFIGS[cfg]
        for seed in seeds:
            run_name = f"{cfg}_seed{seed}"
            run_dir = os.path.join(args.out_dir, run_name)
            cmd = [sys.executable, os.path.join(HERE, script)] + cargs + [
                "--data-path", args.data_path, "--metadata-csv", args.metadata_csv,
                "--sites-csv", args.sites_csv, "--out-dir", args.out_dir, "--run-name", run_name,
                "--seed", str(seed), "--device", args.device]
            if cfg.startswith("exp3"):
                if not args.fold_csv_exp3:
                    raise SystemExit("--fold-csv-exp3 required for exp3 configs")
                cmd += ["--fold-csv", args.fold_csv_exp3]
            if cfg.startswith("geo"):
                if not args.fold_csv_geo:
                    raise SystemExit("--fold-csv-geo required for geo configs")
                cmd += ["--fold-csv", args.fold_csv_geo]
            cmd += args.extra.split()
            done = bool(glob.glob(os.path.join(run_dir, "*_summary.json")))
            if not args.aggregate_only and not done:
                print(" ".join(cmd), flush=True)
                if not args.dry_run:
                    subprocess.run(cmd, check=True)
            for r in summaries_for(run_dir):
                rows.append({"config": cfg, "seed": seed, **r})

    if not rows:
        print("no summaries found yet")
        return
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(args.out_dir, "seeds_summary_runs.csv"), index=False)
    # For spatial experiments, first pool folds within a seed (sites are disjoint across folds):
    # recompute medians from the concatenated per-site metrics where available.
    per_seed = []
    for (cfg, seed), g in runs.groupby(["config", "seed"]):
        rd = os.path.join(args.out_dir, f"{cfg}_seed{seed}")
        sm_path = os.path.join(rd, "all_site_metrics.csv")
        if not os.path.exists(sm_path):
            sm_path = os.path.join(rd, "run_site_metrics.csv")
        rec = {"config": cfg, "seed": seed, "val_rmse_mm_pooled_mean_over_folds": g["val_rmse_mm_pooled"].mean()}
        if os.path.exists(sm_path):
            sm = pd.read_csv(sm_path)
            rec.update({"test_median_KGE": sm["KGE"].median(), "test_median_NSE": sm["NSE"].median(),
                        "test_mean_KGE": sm["KGE"].mean(), "test_median_bias_mm": sm["bias"].median(),
                        "test_frac_KGE_lt0": (sm["KGE"] < 0).mean(), "n_sites": len(sm)})
        per_seed.append(rec)
    per_seed = pd.DataFrame(per_seed)
    per_seed.to_csv(os.path.join(args.out_dir, "seeds_summary_per_seed.csv"), index=False)
    metrics = [c for c in per_seed.columns if c not in ("config", "seed")]
    agg = per_seed.groupby("config")[metrics].agg(["mean", "std", "min", "max"])
    agg.columns = ["_".join(c) for c in agg.columns]
    agg["n_seeds"] = per_seed.groupby("config").size()
    agg.reset_index().to_csv(os.path.join(args.out_dir, "seeds_summary.csv"), index=False)

    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Configuration & $n_\mathrm{seeds}$ & Median KGE & Median NSE & Median bias (mm) \\", r"\midrule"]
    for cfg, r in agg.iterrows():
        def ms(k, f="{:.3f}"):
            if f"{k}_mean" not in r or pd.isna(r[f"{k}_mean"]):
                return "--"
            return (f + r" $\pm$ " + f).format(r[f"{k}_mean"], 0 if pd.isna(r[f"{k}_std"]) else r[f"{k}_std"])
        lines.append(f"{cfg.replace('_', ' ')} & {int(r['n_seeds'])} & {ms('test_median_KGE')} & "
                     f"{ms('test_median_NSE')} & {ms('test_median_bias_mm', '{:.1f}')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(args.out_dir, "seeds_summary.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(agg.to_string())


if __name__ == "__main__":
    main()
