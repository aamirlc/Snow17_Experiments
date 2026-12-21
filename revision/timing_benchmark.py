"""Computational timing of the hybrid model components with a documented protocol.

Reviewer concern addressed (round 2, minor comment): "Computational timing needs the
hardware, batch size, sequence length, precision, number of repetitions, and timing
protocol. The reported component times also sum to more than the stated total."

Protocol
1. Print hardware/software: GPU name, CUDA/cuDNN, torch, CPU, Python, number of threads.
2. Build the real components from the repository: ParameterLSTM (h=--hidden-size,
   lat/elev statics unless --no-statics), the vmapped differentiable SNOW-17 (per-sample
   lat/elev), and the baseline LSTM (same LSTM, 1 output) for reference.
3. Synthetic but physically plausible inputs (batch B, sequence T, 4 forcings): precip
   gamma-distributed (mm/d), tavg seasonal sinusoid (C); the inputs do not affect cost.
   LSTM runs in float32 (``--lstm-dtype``); SNOW-17 runs in float64 (its internal states
   are float64 by construction).
4. Each measured block is: ``torch.cuda.synchronize()`` -> start timer
   (``time.perf_counter``) -> block -> ``torch.cuda.synchronize()`` -> stop. ``--warmup``
   un-timed iterations precede ``--reps`` timed ones. Blocks timed, all in inference mode
   (``torch.no_grad``) and, with ``--train-step``, also forward+backward:
     lstm   : LSTM forward + sigmoid parameter scaling
     snow17 : SNOW-17 forward on pre-computed parameters
     total  : LSTM + scaling + SNOW-17 in ONE timed block (measured, not summed)
     baseline_lstm : baseline LSTM forward
   Because 'total' is measured directly, lstm + snow17 can differ slightly from total
   (synchronisation and launch overheads); both are reported.
5. Report mean +- sd (and median) in ms per batch and per sample, and samples/s.
Output: printed table + ``--out-json`` (optional) with everything above.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time

import numpy as np

import rev_common as rc


def hw_info(device):
    import torch

    info = {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
            "cpu": platform.processor() or platform.machine(), "torch_threads": torch.get_num_threads(),
            "device": str(device)}
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        info.update({"gpu": p.name, "gpu_mem_GB": round(p.total_memory / 1e9, 1), "cuda": torch.version.cuda,
                     "cudnn": torch.backends.cudnn.version(), "cudnn_benchmark": torch.backends.cudnn.benchmark})
    return info


def timeit(fn, device, warmup, reps):
    import torch

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        fn()
    sync()
    out = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        out.append((time.perf_counter() - t0) * 1e3)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seq-length", type=int, default=365)
    ap.add_argument("--hidden-size", type=int, default=64)
    ap.add_argument("--pred-length", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--lstm-dtype", choices=["float32", "float64"], default="float32")
    ap.add_argument("--no-statics", action="store_true")
    ap.add_argument("--train-step", action="store_true", help="also time forward+backward of the hybrid")
    ap.add_argument("--snow-backend", choices=["torch", "fused"], default="torch",
                    help="SNOW-17 time loop: PyTorch reference (default) or the compiled fused loop")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    import torch

    rc.set_seed(args.seed, deterministic=False)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    info = hw_info(device)
    B, T = args.batch_size, args.seq_length
    dt = torch.float32 if args.lstm_dtype == "float32" else torch.float64
    use_st = not args.no_statics

    lstm = rc.build_model("hybrid", 4, args.hidden_size, use_st).to(device=device, dtype=dt).eval()
    base = rc.build_model("baseline", 4, args.hidden_size, use_st).to(device=device, dtype=dt).eval()
    snow = rc.build_snow_model(args.snow_backend)

    rng = np.random.default_rng(args.seed)
    doy = (np.arange(T)[None, :] + rng.integers(0, 365, (B, 1))) % 365 + 1
    tavg = 8 * np.sin(2 * np.pi * (doy - 110) / 365) + rng.normal(0, 3, (B, T))
    prec = np.where(rng.random((B, T)) < 0.3, rng.gamma(1.5, 6, (B, T)), 0.0)
    x = torch.randn(B, T, 4, device=device, dtype=dt)
    statics_raw = torch.tensor(np.c_[rng.uniform(35, 48, B), rng.uniform(1500, 3500, B)], device=device)
    s_norm = ((statics_raw - statics_raw.mean(0)) / statics_raw.std(0)).to(dt)
    jday = torch.tensor(doy, dtype=torch.float64, device=device)
    P = torch.tensor(prec, dtype=torch.float64, device=device)
    Ta = torch.tensor(tavg, dtype=torch.float64, device=device)
    lat, elev = statics_raw[:, 0].double(), statics_raw[:, 1].double()

    def lstm_fwd():
        raw = lstm(x, s_norm) if use_st else lstm(x)
        return {k: v.double() for k, v in rc.scale_params(raw).items()}

    with torch.no_grad():
        p0 = lstm_fwd()

    def snow_fwd(p=p0):
        return snow(jday, P, Ta, lat, elev, rc.DT_HOURS, p["scf"], p["uadj"], rc.MBASE, p["mfmax"], p["mfmin"],
                    p["tipm"], rc.NMF, p["plwhc"], p["pxtemp1"], p["pxtemp2"])

    def total():
        return snow_fwd(lstm_fwd())

    def base_fwd():
        return base(x, s_norm) if use_st else base(x)

    res = {}
    with torch.no_grad():
        res["lstm"] = timeit(lstm_fwd, device, args.warmup, args.reps)
        res["snow17"] = timeit(snow_fwd, device, args.warmup, args.reps)
        res["total"] = timeit(total, device, args.warmup, args.reps)
        res["baseline_lstm"] = timeit(base_fwd, device, args.warmup, args.reps)
    if args.train_step:
        lstm.train()
        opt = torch.optim.Adam(lstm.parameters(), lr=1e-3)
        oo = torch.rand(B, args.pred_length, device=device, dtype=torch.float64) * 100

        def step():
            opt.zero_grad()
            y = total()[:, -args.pred_length:]
            loss = torch.nn.functional.mse_loss(y, oo)
            loss.backward()
            opt.step()

        res["total_train_step"] = timeit(step, device, max(1, args.warmup // 2), max(3, args.reps // 4))

    rows = {}
    for k, v in res.items():
        m, s = statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)
        rows[k] = {"mean_ms": m, "sd_ms": s, "median_ms": statistics.median(v), "n_reps": len(v),
                   "mean_ms_per_sample": m / B, "samples_per_s": B / (m / 1e3)}
    out = {"hardware": info,
           "protocol": {"batch_size": B, "seq_length": T, "hidden_size": args.hidden_size,
                        "lstm_dtype": args.lstm_dtype, "snow17_dtype": "float64",
                        "snow17_backend": args.snow_backend, "statics": use_st,
                        "warmup": args.warmup, "reps": args.reps, "timer": "perf_counter + cuda.synchronize",
                        "mode": "inference (torch.no_grad)" + (" + train step" if args.train_step else "")},
           "results": rows,
           "check_lstm_plus_snow17_minus_total_ms": rows["lstm"]["mean_ms"] + rows["snow17"]["mean_ms"] - rows["total"]["mean_ms"]}
    print(json.dumps(info, indent=2))
    print(f"\nB={B} T={T} h={args.hidden_size} LSTM {args.lstm_dtype} / SNOW-17 float64, "
          f"warmup={args.warmup}, reps={args.reps}")
    print(f"{'block':<18}{'mean ms':>10}{'sd ms':>10}{'median':>10}{'ms/sample':>12}{'samples/s':>12}")
    for k, r in rows.items():
        print(f"{k:<18}{r['mean_ms']:>10.2f}{r['sd_ms']:>10.2f}{r['median_ms']:>10.2f}"
              f"{r['mean_ms_per_sample']:>12.4f}{r['samples_per_s']:>12.1f}")
    print(f"lstm + snow17 - total = {out['check_lstm_plus_snow17_minus_total_ms']:.2f} ms")
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as fh:
            json.dump(out, fh, indent=2, default=str)


if __name__ == "__main__":
    main()
