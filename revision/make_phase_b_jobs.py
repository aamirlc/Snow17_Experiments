"""Write the Phase B run matrix as a job file for ``run_queue.py``.

Every (experiment, model, seed) is one job. Models use their original training recipes
(``rev_common.MODEL_RECIPES``; hybrid with the validated fused SNOW-17 backend), the
734-site cohort, the temperature-QC'd data, max 30 epochs with early stopping
(patience 5) on validation loss, and the shared fold tables from ``make_fold_tables.py``.

Matrix
  main    : exp2 (temporal), exp3_random (main-text Exp 3), exp3_ward (SI S6.5), geo (SI S6)
            x {hybrid, baseline} x seeds
  ablation: exp2 hybrid variants static_seq (one parameter set per sequence),
            static_site (MLP on lat/elev -> one parameter set per site), p_tmean (LSTM sees
            P and Tmean only) x seeds
  sweep   : exp2 x {hybrid, baseline} x h in {32, 64, 128} x 3 seeds, validation only
            (--skip-test; aggregate with ``hidden_size_sweep.py --aggregate-only``)
"""
import argparse
import os
import shlex

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [42, 142, 242, 342, 442]
SWEEP_SEEDS = [42, 142, 242]
SPATIAL = {"exp3_random": ("folds_exp3_random.csv", "cluster"),
           "exp3_ward": ("folds_exp3_ward.csv", "cluster"),
           "geo": ("folds_geo.csv", "geographic")}
ABLATIONS = {"static_seq": ["--param-mode", "static_seq", "--collapse", "mean"],
             "static_site": ["--param-mode", "static_site"],
             "p_tmean": ["--forcings", "p_tmean"]}
MODEL_FLAGS = {"hybrid": ["--snow-backend", "fused", "--fast-loader", "gpu"],
               "baseline": ["--fast-loader", "cpu"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", required=True)
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--metadata-csv", required=True)
    ap.add_argument("--folds-dir", required=True, help="output of make_fold_tables.py")
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out", required=True, help="job file to write")
    ap.add_argument("--groups", nargs="+", default=["main", "ablation", "sweep"])
    args = ap.parse_args()

    common = ["--data-path", args.data_path, "--metadata-csv", args.metadata_csv,
              "--sites-csv", os.path.join(args.folds_dir, "sites734.csv"), "--skip-site-filter",
              "--device", "cuda:0", "--torch-threads", "8"]
    jobs = []

    def add(kind, out_dir, run_name, script, extra):
        cmd = [args.python, os.path.join(HERE, script)] + extra + common + [
            "--out-dir", out_dir, "--run-name", run_name]
        jobs.append((kind, os.path.join(out_dir, run_name), shlex.join(cmd)))

    if "main" in args.groups:
        out = os.path.join(args.runs_dir, "main")
        for seed in SEEDS:
            for model in ("hybrid", "baseline"):
                f = ["--model", model, "--seed", str(seed)] + MODEL_FLAGS[model]
                add(model, out, f"exp2_{model}_seed{seed}", "temporal_regional.py", f)
                for design, (csv, src) in SPATIAL.items():
                    add(model, out, f"{design}_{model}_seed{seed}", "spatial_holdout.py",
                        f + ["--fold-csv", os.path.join(args.folds_dir, csv), "--fold-source", src,
                             "--exp-label", design])
    if "ablation" in args.groups:
        out = os.path.join(args.runs_dir, "ablation")
        for seed in SEEDS:
            for name, flags in ABLATIONS.items():
                add("hybrid", out, f"exp2_{name}_seed{seed}", "temporal_regional.py",
                    ["--model", "hybrid", "--seed", str(seed)] + flags + MODEL_FLAGS["hybrid"])
    if "sweep" in args.groups:
        out = os.path.join(args.runs_dir, "sweep")
        for model in ("hybrid", "baseline"):
            for h in (32, 64, 128):
                for seed in SWEEP_SEEDS:
                    add(model, out, f"sweep_exp2_{model}_h{h}_seed{seed}", "temporal_regional.py",
                        ["--model", model, "--seed", str(seed), "--hidden-size", str(h), "--skip-test"]
                        + MODEL_FLAGS[model])
    with open(args.out, "w") as fh:
        for j in jobs:
            fh.write("\t".join(j) + "\n")
    print(f"{len(jobs)} jobs -> {args.out}")


if __name__ == "__main__":
    main()
