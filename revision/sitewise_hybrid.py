"""Exp 1 (site-wise) hybrid: one LSTM -> SNOW-17 model per site (fixed SNOW-17, fused backend).

Original: hybrid_train_eval_spatial.temporal_site_individual_training (TemporalSnotelDataset,
70/15/15 chronological per site, seq 365 / stride 5 / pred 15, MSE on raw SWE of the last 15
days, Adam 1e-3, no wd, clip 1.0, per-site normalisation from the site's own training split,
batch<=256, patience 15 (function default), statics (z-scored lat/elev) into the LSTM).
"""
from __future__ import annotations

import os
import time

import pandas as pd

import rev_common as rc
import sitewise_common as sc

SEED = 42


def make_cfg(backend="fused", epochs=50, patience=15, batch_size=256, device="cuda:0", seed=SEED):
    return rc.RunConfig(model_kind="hybrid", param_mode="dynamic", forcings="all", use_statics=True,
                        hidden_size=64, seq_length=365, stride=5, pred_length=15, batch_size=batch_size,
                        lr=1e-3, weight_decay=0.0, epochs=epochs, patience=patience, min_delta=1e-6,
                        clip_grad=1.0, seed=seed, deterministic=True, device=device,
                        snow_backend=backend, fast_loader="gpu", save_val_predictions=True)


def run_site(site, data_path, meta, out_dir, cfg, extra=None):
    from hybrid_train_eval_temporal import TemporalRegionalDataset

    os.makedirs(out_dir, exist_ok=True)
    kw = dict(basins=[site], path=data_path, seq_length=cfg.seq_length, stride=cfg.stride,
              pred_length=cfg.pred_length, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, metadata=meta)
    tr = TemporalRegionalDataset(period="train", **kw)
    va = TemporalRegionalDataset(period="val", means=tr.get_means(), stds=tr.get_stds(), **kw)
    te = TemporalRegionalDataset(period="test", means=tr.get_means(), stds=tr.get_stds(), **kw)
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(f"{site}: insufficient data (train/val/test windows {len(tr)}/{len(va)}/{len(te)})")
    # one site: z-score statics with the (single) training site -> constant 0, as the original
    # compute_static_stats (std 0 -> 1) does
    cfg.statics_mean = [meta[site]["latitude"], meta[site]["elevation"]]
    cfg.statics_std = [1.0, 1.0]
    t0 = time.time()
    summ = rc.fit_and_evaluate(tr, va, te, [site], [site], [site], cfg, out_dir, "run",
                               extra_summary={"site": site, "seed": cfg.seed, "data_path": data_path,
                                              "split": {"train": sc.split_info(tr, cfg.pred_length),
                                                        "val": sc.split_info(va, cfg.pred_length),
                                                        "test": sc.split_info(te, cfg.pred_length)},
                                              **(extra or {})})
    summ["train_time_s"] = time.time() - t0
    vdaily = pd.read_csv(os.path.join(out_dir, "run_val_predictions_daily.csv.gz"))
    tdaily = pd.read_csv(os.path.join(out_dir, "run_predictions_daily.csv.gz"))
    summ["val_site"] = sc.metrics_of(vdaily)
    summ["test_site"] = sc.metrics_of(tdaily)
    sc.write_site_outputs(out_dir, site, vdaily, tdaily, summ)
    for f in ["run_val_predictions_daily.csv.gz", "run_predictions_daily.csv.gz", "run_val_site_metrics.csv",
              "run_site_metrics.csv", "run_predictions_raw.csv.gz"]:
        p = os.path.join(out_dir, f)
        if os.path.exists(p):
            os.remove(p)
    os.replace(os.path.join(out_dir, "run_best.pth"), os.path.join(out_dir, "best.pth"))
    os.replace(os.path.join(out_dir, "run_history.csv"), os.path.join(out_dir, "history.csv"))
    if os.path.exists(os.path.join(out_dir, "run_summary.json")):
        os.remove(os.path.join(out_dir, "run_summary.json"))
    return summ
