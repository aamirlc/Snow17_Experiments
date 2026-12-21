"""Training-speed benchmark of the hybrid model on real SNOTEL windows.

Compares the SNOW-17 backends (``torch`` reference loop vs the compiled ``fused`` loop)
and the data loaders (torch ``DataLoader`` vs ``FastBatchLoader`` cpu/gpu) at the
training configuration (batch 256, 365-day windows, LSTM h=64 float32 with lat/elev
statics, SNOW-17 float64, MSE on the last 15 days, grad-clip 1.0, Adam).

Protocol: every timed block is ``cuda.synchronize -> perf_counter -> block ->
cuda.synchronize``; ``--warmup`` untimed repetitions precede ``--reps`` timed ones;
median / mean / sd / min are reported in ms. Blocks:

  snow_fwd, snow_bwd   SNOW-17 alone on fixed parameters (bwd = d sum(SWE[-15:]) / d params)
  step_fwd, step_bwd   full hybrid forward (batch transfer + LSTM + SNOW-17 + loss) / backward
  train_step           zero_grad + forward + backward + clip + Adam step + loss.item()
  loader_epoch         one pass over the loader without any model work (s, and ms/batch)
  train_epoch          rev_common.train_epoch over ``--epoch-batches`` batches (loader included),
                       reported per batch and extrapolated to the full loader length

Example (one free GPU):
  CUDA_VISIBLE_DEVICES=0 python revision/speed_benchmark.py --data-path <data> \\
      --metadata-csv <snotel_locations.csv> --n-sites 24 --out-json bench.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import rev_common as rc
from timing_benchmark import hw_info


def stats(ms):
    return {"median_ms": statistics.median(ms), "mean_ms": statistics.mean(ms),
            "sd_ms": statistics.stdev(ms) if len(ms) > 1 else 0.0, "min_ms": min(ms), "n": len(ms)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--metadata-csv", required=True)
    ap.add_argument("--n-sites", type=int, default=24)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--hidden-size", type=int, default=64)
    ap.add_argument("--backends", nargs="+", default=["torch", "fused"])
    ap.add_argument("--loaders", nargs="+", default=["off", "cpu", "gpu"])
    ap.add_argument("--snow-dtypes", nargs="+", default=["float64"], choices=["float64", "float32"],
                    help="precision for the SNOW-17-only blocks (training steps always use float64)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--reps-torch", type=int, default=5, help="timed reps for the slow torch backend")
    ap.add_argument("--epoch-batches", type=int, default=100)
    ap.add_argument("--epoch-batches-torch", type=int, default=5)
    ap.add_argument("--torch-threads", type=int, default=0, help="torch.set_num_threads (0 = default)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    import torch
    from src.diff_snow17 import SNOW17Diff
    from src.snotel_dataset import SnotelDataset

    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    print(f"torch intra-op threads: {torch.get_num_threads()}")
    device = torch.device(args.device)
    cuda = device.type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    def timeit(fn, warmup, reps):
        for _ in range(warmup):
            fn()
        out = []
        for _ in range(reps):
            sync()
            t0 = time.perf_counter()
            fn()
            sync()
            out.append((time.perf_counter() - t0) * 1e3)
        return stats(out)

    meta = rc.read_metadata(args.metadata_csv)
    allsites = sorted(f[:-5] for f in os.listdir(os.path.join(args.data_path, "snotel_raw"))
                      if f.endswith(".zarr") and f[:-5] in meta)
    cand = allsites[::max(1, len(allsites) // (2 * args.n_sites))]
    sites = rc.filter_sites(cand, args.data_path, metadata=meta)[:args.n_sites]
    t0 = time.perf_counter()
    ds = SnotelDataset(basins=sites, path=args.data_path, metadata=meta)
    t_build = time.perf_counter() - t0
    print(f"{len(sites)} sites, {len(ds)} windows, dataset build {t_build:.1f} s")

    base = dict(device=args.device, deterministic=False, batch_size=args.batch_size,
                hidden_size=args.hidden_size, seed=args.seed)
    st = rc.statics_stats(sites, meta)
    res = {"snow_only": {}, "train": {}, "loader": {}}

    # ---- SNOW-17 alone ------------------------------------------------------------------
    cfg0 = rc.RunConfig(**base, statics_mean=st["mean"], statics_std=st["std"])
    rc.set_seed(args.seed, deterministic=False)
    net = rc.build_model("hybrid", 4, args.hidden_size, True).to(device)
    batch = next(iter(rc.make_loader(ds, cfg0, shuffle=True)))
    x, _y, _s, d, oi, _oo, statics = [t.to(device) for t in batch]
    with torch.no_grad():
        raw = net(x, rc._norm_statics(statics, cfg0))
    jday = rc.day_of_year_from_batch(d)
    for dname in args.snow_dtypes:
        dt = getattr(torch, dname)
        for be in args.backends:
            snow = SNOW17Diff(backend=be, dtype=dt)
            p = {k: v.to(dt).requires_grad_() for k, v in rc.scale_params(raw).items()}
            a = (jday.to(dt), oi[:, :, 0].to(dt), oi[:, :, 1].to(dt), statics[:, 0].to(dt),
                 statics[:, 1].to(dt), rc.DT_HOURS, p["scf"], p["uadj"], rc.MBASE, p["mfmax"],
                 p["mfmin"], p["tipm"], rc.NMF, p["plwhc"], p["pxtemp1"], p["pxtemp2"])
            reps = args.reps_torch if be == "torch" else args.reps
            hold = {}

            def fwd():
                hold["y"] = snow(*a)[:, -15:].sum()

            def bwd():
                torch.autograd.grad(hold["y"], list(p.values()), retain_graph=True)

            r = {"fwd": timeit(fwd, 1 if be == "torch" else args.warmup, reps),
                 "bwd": timeit(bwd, 1 if be == "torch" else args.warmup, reps)}
            res["snow_only"][f"{be}/{dname}"] = r
            print(f"snow17 {be:<6}{dname}: fwd {r['fwd']['median_ms']:9.3f} ms  bwd {r['bwd']['median_ms']:9.3f} ms")

    # ---- loaders ------------------------------------------------------------------------
    for ld in args.loaders:
        cfg = rc.RunConfig(**base, fast_loader=ld)
        t0 = time.perf_counter()
        loader = rc.make_loader(ds, cfg, shuffle=True)
        sync()
        t_setup = time.perf_counter() - t0
        ts = []
        for _ in range(3):
            sync()
            t0 = time.perf_counter()
            n = 0
            for b in loader:
                n += 1
            sync()
            ts.append(time.perf_counter() - t0)
        res["loader"][ld] = {"setup_s": t_setup, "epoch_s_median": statistics.median(ts),
                             "ms_per_batch": statistics.median(ts) / n * 1e3, "batches": n}
        print(f"loader {ld:<4}: setup {t_setup:.2f} s, epoch {statistics.median(ts):.3f} s "
              f"({statistics.median(ts) / n * 1e3:.3f} ms/batch, {n} batches)")

    # ---- training step / epoch ------------------------------------------------------------
    for be in args.backends:
        for ld in args.loaders:
            if be == "torch" and ld != "off":
                continue
            cfg = rc.RunConfig(**base, snow_backend=be, fast_loader=ld,
                               statics_mean=st["mean"], statics_std=st["std"])
            rc.set_seed(args.seed, deterministic=False)
            model = rc.build_model("hybrid", 4, args.hidden_size, True).to(device)
            snow = rc.build_snow_model(be)
            opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
            loader = rc.make_loader(ds, cfg, shuffle=True)
            batch = next(iter(loader))
            hold = {}

            def fwd():
                opt.zero_grad()
                hold["loss"] = rc.hybrid_step(model, snow, batch, cfg)[0]

            def bwd():
                hold["loss"].backward(retain_graph=True)

            def step():
                opt.zero_grad()
                loss = rc.hybrid_step(model, snow, batch, cfg)[0]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.clip_grad)
                opt.step()
                return float(loss.item())

            slow = be == "torch"
            w, reps = (1, args.reps_torch) if slow else (args.warmup, args.reps)
            r = {"step_fwd": timeit(fwd, w, reps), "step_bwd": timeit(bwd, w, reps),
                 "train_step": timeit(step, w, reps)}

            nb = args.epoch_batches_torch if slow else args.epoch_batches
            nb = min(nb, len(loader))

            class Head:  # first nb batches of the loader
                def __iter__(self):
                    for i, b in enumerate(loader):
                        if i >= nb:
                            return
                        yield b

            sync()
            t0 = time.perf_counter()
            rc.train_epoch(model, snow, Head(), opt, cfg)
            sync()
            per_batch = (time.perf_counter() - t0) / nb
            r["train_epoch"] = {"batches_timed": nb, "ms_per_batch": per_batch * 1e3,
                                "epoch_s_extrapolated": per_batch * len(loader),
                                "loader_batches": len(loader)}
            res["train"][f"{be}/loader={ld}"] = r
            print(f"train {be:<6} loader={ld:<4}: fwd {r['step_fwd']['median_ms']:8.2f}  "
                  f"bwd {r['step_bwd']['median_ms']:8.2f}  step {r['train_step']['median_ms']:8.2f} ms | "
                  f"epoch loop {per_batch * 1e3:8.2f} ms/batch -> {per_batch * len(loader):8.1f} s "
                  f"for {len(loader)} batches")

    out = {"hardware": hw_info(device),
           "protocol": {"batch_size": args.batch_size, "seq_length": 365, "hidden_size": args.hidden_size,
                        "lstm_dtype": "float32", "snow17_dtype_training": "float64", "warmup": args.warmup,
                        "reps": args.reps, "reps_torch": args.reps_torch, "n_sites": len(sites),
                        "n_windows": len(ds), "dataset_build_s": t_build,
                        "timer": "perf_counter + cuda.synchronize",
                        "torch_threads": torch.get_num_threads()},
           "results": res}
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as fh:
            json.dump(out, fh, indent=2, default=str)


if __name__ == "__main__":
    main()
