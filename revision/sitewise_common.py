"""Shared helpers for the Exp 1 (site-wise) re-run: split info, daily outputs, summary."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import rev_common as rc

DEFAULT_META = "/home/andrbenn/snow17_hybrid_revisions/all_of_aamirs_stuff/hybrid_model/csv_spare/snotel_locations.csv"


def read_meta(path):
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    key = cols.get("paths") or cols.get("site_id")
    return {str(r[key]): {"latitude": float(r[cols["latitude"]]), "elevation": float(r[cols["elevation"]])}
            for _, r in df.iterrows()}


def split_info(ds, pred_length):
    """first/last evaluated (target) date and number of windows of a dataset."""
    d = np.asarray(ds.full_dates).astype("datetime64[D]")
    return {"n_windows": int(len(ds)),
            "period_start": str(d[:, 0].min()), "period_end": str(d[:, -1].max()),
            "first_target_date": str(d[:, -pred_length].min()), "last_target_date": str(d[:, -1].max())}


def write_site_outputs(out_dir, site, val_daily, test_daily, summary):
    v = val_daily.copy(); v.insert(0, "split", "val")
    t = test_daily.copy(); t.insert(0, "split", "test")
    df = pd.concat([v, t], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df.to_csv(os.path.join(out_dir, "predictions_daily.csv.gz"), index=False)
    tmp = os.path.join(out_dir, "summary.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    os.replace(tmp, os.path.join(out_dir, "summary.json"))   # written last = completion marker


def metrics_of(daily):
    sm = rc.site_metrics(daily)
    return {k: (None if pd.isna(sm[k].iloc[0]) else float(sm[k].iloc[0])) for k in ["NSE", "KGE", "RMSE", "bias"]} | {"n_days": int(sm["n_days"].iloc[0])}
