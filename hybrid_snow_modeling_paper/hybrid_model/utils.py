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

def get_julian_day(timestamps_ns):
    """
    Returns julian day from nanosecond timestamps with the shape (batch, seq).
    """

    # Convert nanoseconds to seconds
    timestamps_sec = timestamps_ns.squeeze(-1) / 1e9  # Shape: (batch, seq)

    # reference epoch
    epoch = datetime(1970, 1, 1)

    # Vectorized Julian day computation
    julian_days = torch.empty_like(timestamps_sec, dtype=torch.int32)
    for i in range(timestamps_sec.shape[0]):  
        for j in range(timestamps_sec.shape[1]):  
            timestamp = timestamps_sec[i, j].item()
            date = epoch + timedelta(seconds=timestamp)
            julian_days[i, j] = date.timetuple().tm_yday

    return julian_days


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