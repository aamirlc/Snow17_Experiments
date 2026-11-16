"""Driver for Exp 1 (site-wise) re-run. Resumable; one process loops over its shard of sites.

  python run_sitewise.py --model hybrid|lstm --data-path DATA --out-root RUNS --sites-file F
         [--shard i --nshards n] [--sites a,b,c] [--backend fused|torch] [--torch-threads 2]
  python run_sitewise.py --aggregate --out-root RUNS     # writes <out-root>/<model>_site_metrics.csv + stats
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def aggregate(out_root):
    import pandas as pd
    for m in ("hybrid", "lstm"):
        rows = []
        d = os.path.join(out_root, m)
        if not os.path.isdir(d):
            continue
        for s in sorted(os.listdir(d)):
            p = os.path.join(d, s, "summary.json")
            if os.path.exists(p):
                j = json.load(open(p))
                t = j["test_site"]; v = j["val_site"]; sp = j["split"]["test"]
                rows.append({"site_id": s, "test_KGE": t["KGE"], "test_NSE": t["NSE"], "test_bias": t["bias"],
                             "test_RMSE": t["RMSE"], "test_n_days": t["n_days"], "val_KGE": v["KGE"],
                             "val_NSE": v["NSE"], "best_epoch": j["best_epoch"], "epochs_run": j["epochs_run"],
                             "train_time_s": j.get("train_time_s"), "test_first_target": sp["first_target_date"],
                             "test_last_target": sp["last_target_date"], "test_period_start": sp["period_start"]})
        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(os.path.join(out_root, f"{m}_site_metrics.csv"), index=False)
            print(m, len(df), "sites; median KGE %.4f NSE %.4f bias %.3f mm" % (
                df.test_KGE.median(), df.test_NSE.median(), df.test_bias.median()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["hybrid", "lstm"])
    ap.add_argument("--data-path")
    ap.add_argument("--out-root", default="/home/andrbenn/snow17_hybrid_revisions/runs/exp1_sitewise")
    ap.add_argument("--sites-file", default="/home/andrbenn/snow17_hybrid_revisions/runs/exp1_sitewise/sites_734.txt")
    ap.add_argument("--metadata-csv", default=None)
    ap.add_argument("--sites", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--backend", default="fused", choices=["fused", "torch"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--torch-threads", type=int, default=2)
    ap.add_argument("--legacy-relu", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the model dir (e.g. _ref, _origdata)")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        return aggregate(a.out_root)
    import torch
    torch.set_num_threads(a.torch_threads)
    import sitewise_common as sc
    meta = sc.read_meta(a.metadata_csv or sc.DEFAULT_META)
    sites = a.sites.split(",") if a.sites else [l.strip() for l in open(a.sites_file) if l.strip()]
    sites = sites[a.shard::a.nshards]
    if a.model == "hybrid":
        import sitewise_hybrid as mod
    else:
        import sitewise_baseline as mod
    for i, s in enumerate(sites):
        od = os.path.join(a.out_root, a.model + a.tag, s)
        if os.path.exists(os.path.join(od, "summary.json")):
            continue
        t0 = time.time()
        torch.cuda.empty_cache()
        try:
            if a.model == "hybrid":
                cfg = mod.make_cfg(a.backend, epochs=a.epochs or 50, patience=a.patience, device=a.device, seed=a.seed)
                try:
                    r = mod.run_site(s, a.data_path, meta, od, cfg)
                except RuntimeError as e:
                    if "fused SNOW-17 disagrees" not in str(e) or a.backend != "fused":
                        raise
                    # degenerate (zero-gradient / no-snow) preflight batch -> NaN rel. diff; use the reference backend
                    cfg = mod.make_cfg("torch", epochs=a.epochs or 50, patience=a.patience, device=a.device, seed=a.seed)
                    r = mod.run_site(s, a.data_path, meta, od, cfg, extra={"fused_fallback_to_torch": str(e)[:300]})
            else:
                r = mod.run_site(s, a.data_path, meta, od, epochs=a.epochs or 50, patience=a.patience,
                                 device=a.device, seed=a.seed, legacy_relu=a.legacy_relu)
            print(f"[{a.shard}] {i + 1}/{len(sites)} {s} ok {time.time() - t0:.1f}s ep={r['best_epoch']}/{r['epochs_run']} "
                  f"test KGE={r['test_site']['KGE'] or float('nan'):.3f} NSE={r['test_site']['NSE'] or float('nan'):.3f}", flush=True)
        except Exception as e:
            traceback.print_exc()
            torch.cuda.empty_cache()
            os.makedirs(od, exist_ok=True)
            json.dump({"site": s, "error": repr(e)}, open(os.path.join(od, "FAILED.json"), "w"))
            print(f"[{a.shard}] {i + 1}/{len(sites)} {s} FAILED {e}", flush=True)


if __name__ == "__main__":
    main()
