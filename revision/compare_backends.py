"""End-to-end check of the opt-in fast path against the reference on real data.

Trains the hybrid model for ``--epochs`` epoch(s) on a subset of SNOTEL sites three (or
four) times with the same seed and the deterministic settings of the revision runs:

  ref    : SNOW-17 backend 'torch' + torch DataLoader            (the default path)
  ref2   : the same again (``--repeat-reference``)                -> run-to-run noise floor
  fused  : SNOW-17 backend 'fused' + torch DataLoader
  fast   : SNOW-17 backend 'fused' + FastBatchLoader ('gpu' on CUDA, else 'cpu')

and reports, relative to ``ref``: the maximum relative difference of the per-batch
training-loss curve, of the final weights, and of the predictions (mm) on held-out
windows of the same sites, plus wall time per run. Sites are split in time (first 80 % of
the windows of every site for training, the rest for evaluation) just for this check.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import rev_common as rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--metadata-csv", required=True)
    ap.add_argument("--n-sites", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--torch-threads", type=int, default=0)
    ap.add_argument("--repeat-reference", action="store_true")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    import torch
    from src.snotel_dataset import SnotelDataset

    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    meta = rc.read_metadata(args.metadata_csv)
    allsites = sorted(f[:-5] for f in os.listdir(os.path.join(args.data_path, "snotel_raw"))
                      if f.endswith(".zarr") and f[:-5] in meta)
    cand = allsites[::max(1, len(allsites) // (2 * args.n_sites))]
    sites = rc.filter_sites(cand, args.data_path, metadata=meta)[:args.n_sites]
    common = dict(path=args.data_path, metadata=meta, train_ratio=0.8, val_ratio=0.2)
    ds_tr = SnotelDataset(basins=sites, period="train", **common)
    ds_va = SnotelDataset(basins=sites, period="val", means=ds_tr.get_means(), stds=ds_tr.get_stds(), **common)
    st = rc.statics_stats(sites, meta)
    print(f"{len(sites)} sites, {len(ds_tr)} train / {len(ds_va)} eval windows, "
          f"{-(-len(ds_tr) // args.batch_size)} batches per epoch")

    fl = "gpu" if args.device.startswith("cuda") else "cpu"
    variants = {"ref": dict(snow_backend="torch", fast_loader="off")}
    if args.repeat_reference:
        variants["ref2"] = dict(snow_backend="torch", fast_loader="off")
    variants["fused"] = dict(snow_backend="fused", fast_loader="off")
    variants["fast"] = dict(snow_backend="fused", fast_loader=fl)

    runs = {}
    for name, kw in variants.items():
        cfg = rc.RunConfig(device=args.device, batch_size=args.batch_size, seed=args.seed, deterministic=True,
                           statics_mean=st["mean"], statics_std=st["std"], **kw)
        rc.set_seed(cfg.seed, cfg.deterministic)
        model = rc.build_model("hybrid", 4, cfg.hidden_size, True).to(cfg.device)
        snow = rc.build_snow_model(cfg.snow_backend)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        loader = rc.make_loader(ds_tr, cfg, shuffle=True)
        losses = []
        t0 = time.perf_counter()
        model.train()
        for _ in range(args.epochs):       # same statements as rc.train_epoch, keeping every loss
            for batch in loader:
                opt.zero_grad()
                loss, _, _ = rc.hybrid_step(model, snow, batch, cfg)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.clip_grad)
                opt.step()
                losses.append(float(loss.item()))
        t_train = time.perf_counter() - t0
        t0 = time.perf_counter()
        df, vloss = rc.predict(model, snow, ds_va, cfg, sites)
        t_pred = time.perf_counter() - t0
        w = torch.cat([p.detach().double().flatten().cpu() for p in model.parameters()]).numpy()
        runs[name] = dict(losses=np.array(losses), w=w, pred=df["pred"].values, obs=df["obs"].values,
                          vloss=vloss, t_train=t_train, t_pred=t_pred)
        print(f"[{name:<5}] train {t_train:8.1f} s ({t_train / len(losses) * 1e3:8.2f} ms/batch)  "
              f"predict {t_pred:6.1f} s  first/last batch loss {losses[0]:.6f} / {losses[-1]:.6f}  "
              f"eval loss {vloss:.6f}")

    ref = runs["ref"]
    report = {"n_sites": len(sites), "n_batches": len(ref["losses"]), "variants": {}}
    for name, r in runs.items():
        rel = np.abs(r["losses"] - ref["losses"]) / np.abs(ref["losses"])
        rmse = float(np.sqrt(np.mean((r["pred"] - r["obs"]) ** 2)))
        rep = {"train_s": r["t_train"], "predict_s": r["t_pred"],
               "max_rel_diff_batch_loss": float(rel.max()),
               "rel_diff_first_batch_loss": float(rel[0]),
               "rel_diff_last_batch_loss": float(rel[-1]),
               "max_abs_diff_weights": float(np.abs(r["w"] - ref["w"]).max()),
               "max_abs_diff_pred_mm": float(np.abs(r["pred"] - ref["pred"]).max()),
               "eval_rmse_mm": rmse, "eval_loss": r["vloss"],
               "rel_diff_eval_loss": abs(r["vloss"] - ref["vloss"]) / abs(ref["vloss"])}
        report["variants"][name] = rep
        if name != "ref":
            print(f"{name:<5} vs ref: batch-loss rel diff max {rep['max_rel_diff_batch_loss']:.2e} "
                  f"(first {rep['rel_diff_first_batch_loss']:.2e}, last {rep['rel_diff_last_batch_loss']:.2e}); "
                  f"weights max abs diff {rep['max_abs_diff_weights']:.2e}; "
                  f"pred max abs diff {rep['max_abs_diff_pred_mm']:.2e} mm; "
                  f"eval RMSE {rmse:.4f} vs {report['variants']['ref']['eval_rmse_mm']:.4f} mm; "
                  f"train speed-up x{ref['t_train'] / r['t_train']:.0f}")
    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
