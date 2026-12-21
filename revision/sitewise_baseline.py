"""Exp 1 (site-wise) baseline: one LSTM -> SWE model per site.

Original: baseline_individual.py (SiteLSTM: 1-layer LSTM h=64, last hidden state -> Linear(64,32)-ReLU-
Dropout(0)-Linear(32,1); inputs [PRCPSA,TMAX,TMIN,TAVG] z-scored with the site's own training split;
no statics; target z-scored WTEQ; seq 365 / stride 1 / pred 1; MSE on normalised SWE; Adam 1e-3, wd 1e-4,
ReduceLROnPlateau(0.5, patience 10), grad clip 1.0, batch 256, 50 epochs, early stop patience 15 on val
loss (strict improvement), 70/15/15 chronological split).
Deviation: the original training head ended in ReLU on the *z-scored* SWE (forces SWE >= training mean);
here it is removed by default (matches the published evaluation notebook and rev_common's baseline);
``legacy_relu=True`` restores it. Predictions are clipped at 0 mm.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import rev_common as rc
import sitewise_common as sc

SEED = 42


class SiteLSTM(nn.Module):
    def __init__(self, input_size=4, hidden_size=64, legacy_relu=False):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=1, batch_first=True)
        layers = [nn.Linear(hidden_size, hidden_size // 2), nn.ReLU(), nn.Dropout(0.0),
                  nn.Linear(hidden_size // 2, 1)]
        if legacy_relu:
            layers.append(nn.ReLU())
        self.fc = nn.Sequential(*layers)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def _batches(n, bs, gen=None):
    idx = torch.randperm(n, generator=gen) if gen is not None else torch.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def _predict(model, ds, dev, bs=1024):
    model.eval()
    x = ds.x.to(dev)
    out = []
    with torch.no_grad():
        for b in _batches(len(ds), bs):
            out.append(model(x[b.to(dev)]).cpu())
    return torch.cat(out)[:, 0].double().numpy()


def run_site(site, data_path, meta, out_dir, epochs=50, patience=15, batch_size=256, lr=1e-3,
             weight_decay=1e-4, hidden_size=64, seed=SEED, device="cuda:0", legacy_relu=False, extra=None):
    from hybrid_train_eval_temporal import TemporalRegionalDataset

    os.makedirs(out_dir, exist_ok=True)
    rc.set_seed(seed, True)
    kw = dict(basins=[site], path=data_path, seq_length=365, stride=1, pred_length=1,
              train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, metadata=meta)
    tr = TemporalRegionalDataset(period="train", **kw)
    va = TemporalRegionalDataset(period="val", means=tr.get_means(), stds=tr.get_stds(), **kw)
    te = TemporalRegionalDataset(period="test", means=tr.get_means(), stds=tr.get_stds(), **kw)
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(f"{site}: insufficient data ({len(tr)}/{len(va)}/{len(te)} windows)")
    if len(tr) < 10:
        raise ValueError(f"{site}: <10 training windows")
    wm, ws = float(tr.get_means().WTEQ), float(tr.get_stds().WTEQ)
    dev = torch.device(device)
    model = SiteLSTM(4, hidden_size, legacy_relu).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=10)
    lossf = nn.MSELoss()
    xt, yt = tr.x.to(dev), tr.y.to(dev)
    xv, yv = va.x.to(dev), va.y.to(dev)
    gen = torch.Generator().manual_seed(seed)
    best, best_ep, bad, hist = float("inf"), -1, 0, []
    ckpt = os.path.join(out_dir, "best.pth")
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tl, nb = 0.0, 0
        for b in _batches(len(tr), batch_size, gen):
            b = b.to(dev)
            opt.zero_grad()
            loss = lossf(model(xt[b]), yt[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item(); nb += 1
        tl /= nb
        model.eval()
        vl, nvb = 0.0, 0
        with torch.no_grad():
            for b in _batches(len(va), batch_size):
                b = b.to(dev)
                vl += lossf(model(xv[b]), yv[b]).item(); nvb += 1
        vl /= nvb
        sched.step(vl)
        hist.append({"epoch": ep + 1, "train_loss": tl, "val_loss": vl, "lr": opt.param_groups[0]["lr"],
                     "elapsed_s": time.time() - t0})
        if vl < best:
            best, best_ep, bad = vl, ep, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "wteq_mean": wm, "wteq_std": ws,
                        "legacy_relu": legacy_relu}, ckpt)
        else:
            bad += 1
            if bad >= patience:
                break
    train_time = time.time() - t0
    pd.DataFrame(hist).to_csv(os.path.join(out_dir, "history.csv"), index=False)
    model.load_state_dict(torch.load(ckpt, map_location=dev)["model_state_dict"])

    def daily(ds, split):
        pred = np.clip(_predict(model, ds, dev) * ws + wm, 0.0, None)
        df = pd.DataFrame({"site_id": site, "date": np.asarray(ds.full_dates)[:, -1].astype("datetime64[D]"),
                           "window": np.arange(len(ds)), "obs": ds.wteq.numpy()[:, 0].astype(np.float64),
                           "pred": pred})
        return rc.dedupe_daily(df)

    vd, td = daily(va, "val"), daily(te, "test")
    # test loss on normalised SWE (same quantity as the training loss)
    summ = {"site": site, "model": "lstm_baseline", "seed": seed, "data_path": data_path,
            "config": {"hidden_size": hidden_size, "seq_length": 365, "stride": 1, "pred_length": 1,
                       "epochs": epochs, "patience": patience, "batch_size": batch_size, "lr": lr,
                       "weight_decay": weight_decay, "scheduler": "ReduceLROnPlateau(0.5,10)", "clip_grad": 1.0,
                       "inputs": ["PRCPSA", "TMAX", "TMIN", "TAVG"], "statics": False,
                       "legacy_final_relu": legacy_relu, "split": [0.7, 0.15, 0.15]},
            "git": rc.git_info(), "env": rc.env_info(), "best_epoch": best_ep + 1, "best_val_loss_norm": best,
            "epochs_run": len(hist), "train_time_s": train_time,
            "n_windows": {"train": len(tr), "val": len(va), "test": len(te)},
            "split": {"train": sc.split_info(tr, 1), "val": sc.split_info(va, 1), "test": sc.split_info(te, 1)},
            "val_site": sc.metrics_of(vd), "test_site": sc.metrics_of(td), **(extra or {})}
    sc.write_site_outputs(out_dir, site, vd, td, summ)
    return summ
