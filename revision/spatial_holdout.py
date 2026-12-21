"""Spatial-holdout core (Experiment 3 cluster folds and SI S6 geographic folds).

Reviewer concern addressed (round 2, comment 2): "the geographic holdout reports results
only for the hybrid model ... Evaluate the baseline LSTM in the same geographic folds,
using identical training, validation, and testing sites." This script trains either model
on a *fold-assignment table* (site -> train/val/test role for every fold) that is written
once and then re-used for every model/seed/variant, so all models see identical sites.

Fold table (CSV) columns: site_id, state, group, group_name, role_fold0..role_fold{K-1}
with roles 'train' | 'val' | 'test'. Groups are
  * --fold-source geographic : SI S6 state regions (Cascades WA,OR; Sierra Nevada & Great
    Basin CA,NV; Rocky Mountains CO,WY,MT; Intermountain West UT,ID,AZ,NM,SD);
  * --fold-source cluster    : any site->cluster CSV (column 'cluster' or 'random_cluster'),
    e.g. the Exp 3 assignment file.
For fold k, sites of group k are 'test'; the remaining sites are shuffled with
--split-seed (sorted first, so the split is independent of input order) and 20 % become
'val', 80 % 'train' (as in S6). All available years are used (no temporal partition), via
``SnotelDataset(period='train', train_ratio=1.0)`` exactly like the existing
``hybrid_train_eval_spatial.test_cluster_from_csv``; unlike that function, the val/test
datasets are normalised with the *training* sites' statistics.

Typical use (also see run_revision.sh):
  python spatial_holdout.py --make-folds-only --fold-source geographic \
      --fold-csv folds_geo.csv --sites-csv sites734.csv ...
  python spatial_holdout.py --model hybrid   --fold-csv folds_geo.csv ... --epochs 20 --patience 6
  python spatial_holdout.py --model baseline --fold-csv folds_geo.csv ... --epochs 20 --patience 6
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import rev_common as rc


def build_fold_table(sites, source: str, groups_csv: str = None, val_frac: float = 0.2,
                     split_seed: int = 42) -> pd.DataFrame:
    sites = sorted(set(sites))
    if source == "geographic":
        grp = {s: rc.geographic_region(s) for s in sites}
        names = {k: v[0] for k, v in rc.GEO_REGIONS.items()}
        dropped = [s for s, g in grp.items() if g is None]
        if dropped:
            print(f"[folds] {len(dropped)} sites not in any S6 region, excluded: {dropped[:10]}...")
        grp = {s: g for s, g in grp.items() if g is not None}
    else:
        if groups_csv is None:
            raise SystemExit("--groups-csv required for --fold-source cluster")
        g = pd.read_csv(groups_csv)
        col = "cluster" if "cluster" in g.columns else "random_cluster"
        key = next(c for c in rc.SITE_COLUMNS if c in g.columns)
        m = dict(zip(g[key].astype(str), g[col].astype(int)))
        missing = [s for s in sites if s not in m]
        if missing:
            print(f"[folds] {len(missing)} sites lack a cluster, excluded: {missing[:10]}...")
        grp = {s: m[s] for s in sites if s in m}
        names = {k: f"Cluster {k}" for k in sorted(set(grp.values()))}
    df = pd.DataFrame({"site_id": list(grp), "group": list(grp.values())})
    df["state"] = df["site_id"].map(rc.state_of)
    df["group_name"] = df["group"].map(names)
    rng = np.random.RandomState(split_seed)
    for k in sorted(df["group"].unique()):
        role = np.where(df["group"] == k, "test", "train").astype(object)
        idx = np.where(role == "train")[0]
        idx = idx[np.argsort(df["site_id"].values[idx])]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_frac))
        role[idx[:n_val]] = "val"
        df[f"role_fold{k}"] = role
    counts = df.groupby(["group", "group_name"]).size()
    print("[folds] group sizes:\n" + counts.to_string())
    if source == "geographic":
        for k, n in rc.GEO_EXPECTED_N.items():
            have = int((df["group"] == k).sum())
            if have != n:
                print(f"[folds] WARNING: region {k} has {have} sites, SI S6 states n={n}")
    return df


def fold_ids(table: pd.DataFrame):
    return sorted(int(c.replace("role_fold", "")) for c in table.columns if c.startswith("role_fold"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rc.add_common_args(ap)
    ap.add_argument("--fold-csv", required=True,
                    help="fold table; created (and saved here) if it does not exist")
    ap.add_argument("--fold-source", choices=["geographic", "cluster"], default="geographic")
    ap.add_argument("--groups-csv", default=None, help="site->cluster CSV for --fold-source cluster")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="subset of folds to run")
    ap.add_argument("--make-folds-only", action="store_true")
    ap.add_argument("--exp-label", default=None, help="prefix for run names (default geo|exp3)")
    # make --model optional when only writing folds
    for a in ap._actions:
        if a.dest == "model":
            a.required = False
    args = ap.parse_args()

    meta = rc.read_metadata(args.metadata_csv)
    if os.path.exists(args.fold_csv):
        table = pd.read_csv(args.fold_csv)
        print(f"[folds] re-using {args.fold_csv} ({len(table)} sites)")
    else:
        sites = rc.read_site_list(args.sites_csv)
        if not args.skip_site_filter:
            sites = rc.filter_sites(sites, args.data_path, metadata=meta)
        table = build_fold_table(sites, args.fold_source, args.groups_csv, args.val_frac, args.split_seed)
        os.makedirs(os.path.dirname(os.path.abspath(args.fold_csv)), exist_ok=True)
        table.to_csv(args.fold_csv, index=False)
        print(f"[folds] wrote {args.fold_csv}")
    if args.make_folds_only:
        return
    if args.model is None:
        raise SystemExit("--model is required unless --make-folds-only")
    rc.validate_model_args(args)

    import torch  # noqa: F401
    from src.snotel_dataset import SnotelDataset  # noqa: E402

    label = args.exp_label or ("geo" if args.fold_source == "geographic" else "exp3")
    base_name = args.run_name or rc.default_run_name(args, label)
    out_dir = os.path.join(args.out_dir, base_name)
    os.makedirs(out_dir, exist_ok=True)
    table.to_csv(os.path.join(out_dir, "fold_assignment_used.csv"), index=False)

    results = []
    for k in (args.folds if args.folds else fold_ids(table)):
        role = table[f"role_fold{k}"]
        tr = table.loc[role == "train", "site_id"].tolist()
        va = table.loc[role == "val", "site_id"].tolist()
        te = table.loc[role == "test", "site_id"].tolist()
        print(f"\n=== fold {k}: train {len(tr)}, val {len(va)}, test {len(te)} sites ===")
        cfg = rc.cfg_from_args(args)
        st = rc.statics_stats(tr, meta)
        cfg.statics_mean, cfg.statics_std = st["mean"], st["std"]
        common = dict(path=args.data_path, seq_length=cfg.seq_length, period="train", stride=cfg.stride,
                      pred_length=cfg.pred_length, train_ratio=1.0, metadata=meta)
        ds_tr = SnotelDataset(basins=tr, **common)
        ds_va = SnotelDataset(basins=va, means=ds_tr.get_means(), stds=ds_tr.get_stds(), **common)
        ds_te = None if cfg.skip_test else SnotelDataset(basins=te, means=ds_tr.get_means(),
                                                         stds=ds_tr.get_stds(), **common)
        cfg.wteq_mean = float(ds_tr.get_means()["WTEQ"])
        cfg.wteq_std = float(ds_tr.get_stds()["WTEQ"])
        s = rc.fit_and_evaluate(ds_tr, ds_va, ds_te, tr, va, te, cfg, out_dir, f"fold{k}",
                                extra_summary={"fold": k, "fold_csv": os.path.abspath(args.fold_csv),
                                               "test_group": str(table.loc[role == "test", "group_name"].iloc[0])})
        row = {"fold": k, "test_group": s["test_group"], "best_epoch": s["best_epoch"],
               **{f"val_{a}": b for a, b in s["val"].items()}}
        if "test" in s:
            row.update({f"test_{a}": b for a, b in s["test"].items()})
        results.append(row)
        pd.DataFrame(results).to_csv(os.path.join(out_dir, "folds_summary.csv"), index=False)

    # Concatenate per-fold outputs so downstream analysis sees one file per model.
    if not args.skip_test:
        for kind in ["predictions_daily", "predictions_raw"]:
            parts = []
            for k in (args.folds if args.folds else fold_ids(table)):
                p = os.path.join(out_dir, f"fold{k}_{kind}.csv.gz")
                if os.path.exists(p):
                    d = pd.read_csv(p)
                    d["fold"] = k
                    parts.append(d)
            if parts:
                pd.concat(parts).to_csv(os.path.join(out_dir, f"all_{kind}.csv.gz"), index=False)
        sm = []
        for k in (args.folds if args.folds else fold_ids(table)):
            p = os.path.join(out_dir, f"fold{k}_site_metrics.csv")
            if os.path.exists(p):
                d = pd.read_csv(p)
                d["fold"] = k
                sm.append(d)
        if sm:
            sm = pd.concat(sm)
            sm.to_csv(os.path.join(out_dir, "all_site_metrics.csv"), index=False)
            print("\nOverall: median KGE %.3f, median NSE %.3f over %d sites"
                  % (sm["KGE"].median(), sm["NSE"].median(), len(sm)))
    with open(os.path.join(out_dir, "args.json"), "w") as fh:
        json.dump(vars(args), fh, indent=2)


if __name__ == "__main__":
    main()
