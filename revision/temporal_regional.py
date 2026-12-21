"""Experiment 2 core: one regional model trained on all sites, chronological 70/15/15 split.

Used by the revision for (i) rerunning the hybrid and baseline Exp 2 with the A1 fixes and
identical data pipelines, (ii) the static-parameter / forcing-subset ablations
(``static_param_ablation.py``), (iii) multi-seed runs (``run_seeds.py``) and (iv) the
validation-only hidden-size sweep (``hidden_size_sweep.py``).

Both models use ``hybrid_train_eval_temporal.TemporalRegionalDataset`` (imported, not
copied) with the training-period normalisation passed to the val/test datasets, so the
hybrid and the baseline see identical windows. (The published baseline used
``temporal_dataset.TemporalSnotelDataset`` with stride 2; set ``--stride 2`` to mimic it.)

Reviewer concerns addressed: round-2 comment 1 (rerun after implementation fixes, lat/elev
as LSTM inputs, per-sample lat/elev in SNOW-17), comment 3 (controls for the static vs
dynamic comparison), comment 6 (seeds; validation-only model selection).
"""

from __future__ import annotations

import argparse
import json
import os

import rev_common as rc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rc.add_common_args(ap)
    ap.add_argument("--split", type=float, nargs=3, default=[0.7, 0.15, 0.15])
    ap.add_argument("--exp-label", default="exp2")
    args = ap.parse_args(argv)
    rc.validate_model_args(args)

    from hybrid_train_eval_temporal import TemporalRegionalDataset  # noqa: E402

    meta = rc.read_metadata(args.metadata_csv)
    sites = rc.read_site_list(args.sites_csv)
    if not args.skip_site_filter:
        sites = rc.filter_sites(sites, args.data_path, metadata=meta)
    sites = sorted(sites)

    cfg = rc.cfg_from_args(args)
    st = rc.statics_stats(sites, meta)
    cfg.statics_mean, cfg.statics_std = st["mean"], st["std"]
    tr, va, te = args.split
    common = dict(seq_length=cfg.seq_length, stride=cfg.stride, pred_length=cfg.pred_length,
                  train_ratio=tr, val_ratio=va, test_ratio=te, metadata=meta)
    ds_tr = TemporalRegionalDataset(sites, args.data_path, period="train", **common)
    m, s = ds_tr.get_means(), ds_tr.get_stds()
    ds_va = TemporalRegionalDataset(sites, args.data_path, period="val", means=m, stds=s, **common)
    ds_te = None if cfg.skip_test else TemporalRegionalDataset(sites, args.data_path, period="test",
                                                               means=m, stds=s, **common)
    cfg.wteq_mean, cfg.wteq_std = float(m["WTEQ"]), float(s["WTEQ"])

    run_name = args.run_name or rc.default_run_name(args, args.exp_label)
    out_dir = os.path.join(args.out_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "sites_used.txt"), "w") as fh:
        fh.write("\n".join(sites))
    summary = rc.fit_and_evaluate(ds_tr, ds_va, ds_te, sites, sites, sites, cfg, out_dir, "run",
                                  extra_summary={"split": args.split})
    with open(os.path.join(out_dir, "args.json"), "w") as fh:
        json.dump(vars(args), fh, indent=2)
    return summary


if __name__ == "__main__":
    main()
