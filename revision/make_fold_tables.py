"""Write the site cohort and the fold tables used by every spatial run (both models).

Fold tables reuse the published site splits wherever they exist, so the revised runs keep
the original experiment design and only fix what was wrong:

* ``folds_exp3_random.csv`` (main-text Experiment 3): random 4-way grouping (seed 90,
  ``random_cluster_assignments.csv``). Folds 0-2 reuse the published train/val/test site
  lists (``test_cluster_holdout{k}/*_site_splits.csv``) unchanged. The published fold 3
  trained on clusters {0, 1} only (``isin([0, 1])`` bug in
  ``hybrid_train_eval_spatial.test_cluster_from_csv``); here the omitted cluster-2 sites
  are added to fold 3, 20 % of them to validation (``--split-seed``) and the rest to
  training, keeping the published fold-3 train/val sites as they were.
* ``folds_exp3_ward.csv`` (SI Text S6.5): Ward agglomerative clusters
  (``clustering_k_means/snotel_clusters_4groups/site_clusters.csv``); for each fold the
  non-test sites are split 80/20 into train/val sites with ``--split-seed``.
* ``folds_geo.csv`` (SI Text S6): state-defined regions. Reuses the published
  ``regional_holdout_results/regional_test_<region>_site_splits.csv`` restricted to the
  cohort; cohort sites absent from a published split are assigned by state (test if in
  the held-out region, otherwise train).

All tables: columns site_id, state, group, group_name, role_fold<k> in {train,val,test}.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

import rev_common as rc
from spatial_holdout import build_fold_table

GEO_FILES = {0: "Cascades", 1: "Sierra_Nevada_Great_Basin", 2: "Rocky_Mountains", 3: "Intermountain_West"}


def _split_lists(path):
    d = pd.read_csv(path)
    return {r: set(d[f"{r}_sites"].dropna().astype(str)) for r in ("train", "val", "test")}


def _table_from_groups(cohort, group_of, names):
    df = pd.DataFrame({"site_id": cohort})
    df["group"] = df["site_id"].map(group_of)
    if df["group"].isna().any():
        raise SystemExit(f"sites without a group: {df.loc[df.group.isna(), 'site_id'].tolist()[:10]}")
    df["group"] = df["group"].astype(int)
    df["state"] = df["site_id"].map(rc.state_of)
    df["group_name"] = df["group"].map(names)
    return df


def exp3_random(cohort, assign_csv, splits_dir, seed, val_frac):
    a = pd.read_csv(assign_csv)
    df = _table_from_groups(cohort, dict(zip(a.site_id.astype(str), a.cluster)),
                            {k: f"Cluster {k}" for k in range(4)})
    rng = np.random.RandomState(seed)
    for k in range(4):
        sp = _split_lists(glob.glob(os.path.join(splits_dir, f"test_cluster_holdout{k}", "*site_splits.csv"))[0])
        test = set(df.loc[df.group == k, "site_id"])
        assert sp["test"] == test, f"fold {k}: published test sites differ from cluster {k}"
        role = pd.Series(index=df.site_id, dtype=object)
        for r in ("train", "val", "test"):
            role[list(sp[r] & set(cohort))] = r
        missing = sorted(role[role.isna()].index)
        if missing:  # fold 3: the cluster omitted by the isin([0, 1]) bug
            print(f"[exp3_random] fold {k}: adding {len(missing)} omitted non-test sites "
                  f"(clusters {sorted(df.set_index('site_id').loc[missing, 'group'].unique())})")
            idx = np.array(missing)
            rng.shuffle(idx)
            n_val = int(round(len(idx) * val_frac))
            role[list(idx[:n_val])] = "val"
            role[list(idx[n_val:])] = "train"
        df[f"role_fold{k}"] = df["site_id"].map(role)
    return df


def geo(cohort, splits_dir):
    df = _table_from_groups(cohort, {s: rc.geographic_region(s) for s in cohort},
                            {k: v[0] for k, v in rc.GEO_REGIONS.items()})
    for k, name in GEO_FILES.items():
        sp = _split_lists(os.path.join(splits_dir, f"regional_test_{name}_site_splits.csv"))
        role = {s: r for r in ("train", "val", "test") for s in sp[r]}
        out = []
        for s, g in zip(df.site_id, df.group):
            r = role.get(s)
            expected_test = (g == k)
            if r is None:
                r = "test" if expected_test else "train"
                print(f"[geo] fold {k}: {s} not in published split -> {r}")
            elif (r == "test") != expected_test:
                raise SystemExit(f"[geo] fold {k}: {s} role {r} inconsistent with its state region")
            out.append(r)
        df[f"role_fold{k}"] = out
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orig-dir", required=True, help="the original research directory (read-only)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split-seed", type=int, default=14, help="seed of the original Exp 3 val split")
    ap.add_argument("--val-frac", type=float, default=0.2)
    args = ap.parse_args()
    o = args.orig_dir
    os.makedirs(args.out_dir, exist_ok=True)
    cohort = sorted(pd.read_csv(os.path.join(o, "hybrid_model/csv_spare/cluster_assignments.csv"))
                    .site_id.astype(str))
    pd.DataFrame({"site_id": cohort}).to_csv(os.path.join(args.out_dir, "sites734.csv"), index=False)
    print(f"cohort: {len(cohort)} sites")
    assign = glob.glob(os.path.join(o, "randomized_cluster_experiments_v0",
                                    "random_cluster_cv_random_grouping_for_spatial_holdouts_2_*",
                                    "random_cluster_assignments.csv"))[0]
    tables = {
        "folds_exp3_random.csv": exp3_random(cohort, assign, o, args.split_seed, args.val_frac),
        "folds_exp3_ward.csv": build_fold_table(
            cohort, "cluster", os.path.join(o, "clustering_k_means/snotel_clusters_4groups/site_clusters.csv"),
            args.val_frac, args.split_seed),
        "folds_geo.csv": geo(cohort, os.path.join(o, "regional_holdout_results")),
    }
    for name, t in tables.items():
        assert len(t) == len(cohort) and set(t.site_id) == set(cohort)
        t.to_csv(os.path.join(args.out_dir, name), index=False)
        print(f"\n{name}:")
        for k in sorted(c for c in t.columns if c.startswith("role_fold")):
            print(f"  {k}: " + ", ".join(f"{r}={n}" for r, n in t[k].value_counts().items()))


if __name__ == "__main__":
    main()
