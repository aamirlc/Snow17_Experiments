import torch
import numpy as np
from datetime import datetime, timedelta
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

limits = {
    'uadj': (0, 0.3),
    'mfmax': (0, 2.0),
    'mfmin': (0, 0.5),
    'tipm': (0.1, 1.0),
    'nmf': (0, 0.7),
    'plwhc': (0, 0.5),
    'pxtemp1': (-2, 0),
    'pxtemp2': (0, 2),
}

def get_julian_day(timestamps):
    """
    Returns the day of year (1..366) with shape (batch, seq) as int32.

    Accepts either
      * nanosecond timestamps stored as floats (SnotelDataset: ``df.index.values``
        cast to float32), or
      * day-of-year values (TemporalSnotelDataset / TemporalRegionalDataset store
        ``dayofyear`` directly), which are returned unchanged.

    Previously day-of-year input was interpreted as nanoseconds since 1970-01-01,
    so every day mapped to day 1 (Jan 1) for the temporal experiments.
    Timestamps are rounded to the nearest day because float32 storage of ns
    timestamps has ~2 min resolution and can fall just before midnight.
    """
    t = torch.as_tensor(timestamps)
    if t.dim() == 3:
        t = t.squeeze(-1)
    vals = t.detach().cpu().double().numpy()

    if vals.size == 0 or np.nanmax(vals) <= 366.5:
        return torch.from_numpy(np.rint(vals).astype(np.int32))

    days = np.rint(vals / 86400e9).astype(np.int64).astype('datetime64[D]')
    year_start = days.astype('datetime64[Y]').astype('datetime64[D]')
    doy = (days - year_start).astype(np.int64) + 1
    return torch.from_numpy(doy.astype(np.int32))


def compute_static_stats(statics):
    """
    Mean / std of the static attributes (latitude, elevation) over the unique
    sites of a (training) dataset. ``statics`` is the dataset's ``(n_samples, 2)``
    statics tensor/array (one row per sample, repeated per site). A zero std
    (e.g. a single-site dataset) is replaced by 1.
    """
    arr = np.asarray(torch.as_tensor(statics).detach().cpu().double().numpy())
    unique_sites = np.unique(arr, axis=0)
    mean = unique_sites.mean(axis=0)
    std = unique_sites.std(axis=0)
    std[std == 0] = 1.0
    return {'mean': torch.tensor(mean, dtype=torch.float32),
            'std': torch.tensor(std, dtype=torch.float32)}


def normalize_statics(statics, static_stats):
    """(statics - mean) / std with the training-set stats from compute_static_stats."""
    mean = static_stats['mean'].to(statics.device)
    std = static_stats['std'].to(statics.device)
    return (statics.float() - mean) / std


def param_scaler(x, limits):
    """
    x is a tensor of shape (batch, 8)
    limits is a dictionary containing the limits for each parameter as a tuple

    output is a tensor of the same shape as x using sigmoid to scale the values
    """

    for i, (param, (lower, upper)) in enumerate(limits.items()):
        x[:, i] = torch.sigmoid(x[:, i]) * (upper - lower) + lower

    return x

def compute_metrics(y, y_pred):
    """
    Computes meterics for model evaluation.
    """
    rmse = root_mean_squared_error(y, y_pred) / (y.max() - y.min())
    mae = mean_absolute_error(y, y_pred)
    nse = r2_score(y, y_pred)
    # compute kge
    mean_obs = y.mean()
    mean_pred = y_pred.mean()
    std_obs = y.std()
    std_pred = y_pred.std()
    corr = np.corrcoef(np.stack([y.flatten(), y_pred.flatten()]))[0, 1]

    alpha = std_pred / std_obs
    beta = mean_pred / mean_obs
    kge = 1 - np.sqrt((corr - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)



    return {'RMSE': rmse, 
            'MAE': mae, 
            'NSE': nse,
            'KGE': kge}
# 