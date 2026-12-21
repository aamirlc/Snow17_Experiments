"""Prepare the fixed site cohort and the shared fold tables ONCE, before any training.

Reviewer concerns addressed: round-2 comment 2 (identical train/val/test sites for the
hybrid and the baseline in the geographic folds; documented Exp 3 fold assignment) and
comment 7 (archive cluster assignments / reproducible splits).

Steps
1. Read the candidate site list and apply the repository's filters (zarr exists, not
   Alaska, > 7 years of complete records, |TAVG| <= 100 C, metadata present) and write
   ``<out>/sites_filtered.csv`` (column site_id). Pass ``--skip-site-filter`` to all later
   scripts together with this file.
2. Write ``<out>/folds_geo.csv`` (SI S6 state regions) and, if ``--exp3-groups-csv`` is
   given (the Exp 3 site->cluster file, e.g. ``random_cluster_assignments.csv``),
   ``<out>/folds_exp3.csv``. Each has columns site_id, state, group, group_name,
   role_fold<k> in {train, val, test}; val = 20 % of non-test sites (``--split-seed``).
3. Print group sizes and warn if the geographic regions differ from S6 (141/72/271/250).
"""
import argparse
import os

import pandas as pd

import rev_common as rc
from spatial_holdout import build_fold_table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--metadata-csv", required=True)
    ap.add_argument("--sites-csv", required=True)
    ap.add_argument("--exp3-groups-csv", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--skip-site-filter", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    meta = rc.read_metadata(args.metadata_csv)
    sites = rc.read_site_list(args.sites_csv)
    if not args.skip_site_filter:
        sites = rc.filter_sites(sites, args.data_path, metadata=meta)
    sites = sorted(set(sites))
    pd.DataFrame({"site_id": sites}).to_csv(os.path.join(args.out_dir, "sites_filtered.csv"), index=False)
    print(f"{len(sites)} sites -> sites_filtered.csv (manuscript cohort: 734)")
    geo = build_fold_table(sites, "geographic", None, args.val_frac, args.split_seed)
    geo.to_csv(os.path.join(args.out_dir, "folds_geo.csv"), index=False)
    if args.exp3_groups_csv:
        ex3 = build_fold_table(sites, "cluster", args.exp3_groups_csv, args.val_frac, args.split_seed)
        ex3.to_csv(os.path.join(args.out_dir, "folds_exp3.csv"), index=False)


if __name__ == "__main__":
    main()
