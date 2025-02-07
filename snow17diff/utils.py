import torch
from datetime import datetime, timedelta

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
