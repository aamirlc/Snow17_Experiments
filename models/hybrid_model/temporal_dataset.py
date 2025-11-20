import os
import torch
import numpy as np
import pandas as pd
import xarray as xr
from torch.utils.data import Dataset
from tqdm import tqdm

# ==============================================================================
#  HELPER FUNCTIONS (Corrected)
# ==============================================================================

def load_forcing(path):
    """Load forcing data from zarr file."""
    ds = xr.open_zarr(path)
    df = ds.to_dataframe().dropna()
    df.WTEQ = df.WTEQ * 1000
    df.PRCPSA = df.PRCPSA * 1000
    return df

def reshape_sequences(x, y, seq_length, dates, in_org, wteq, stride=5, pred_length=15):
    """
    CORRECTED RESHAPE FUNCTION FOR RECONSTRUCTION (TARGET OVERLAPS)
    
    Returns:
        Tuple of numpy arrays for sequences.
    """
    n_samples = len(x)
    # The number of sequences is determined by how many times you can step `stride`
    # through the data, ensuring you have a full sequence.
    n_seq = (n_samples - seq_length) // stride + 1
    
    if n_seq <= 0:
        # Return empty arrays with the correct shape if no sequences can be made
        return (np.zeros((0, seq_length, 4)), np.zeros((0, pred_length)), 
                np.zeros((0, seq_length, 1)), np.zeros((0, seq_length, 2)), 
                np.zeros((0, pred_length)))

    # Pre-allocate numpy arrays for efficiency
    x_seq = np.zeros((n_seq, seq_length, 4))
    y_seq = np.zeros((n_seq, pred_length))
    date_seq = np.zeros((n_seq, seq_length, 1))
    in_org_seq = np.zeros((n_seq, seq_length, 2))
    wteq_seq = np.zeros((n_seq, pred_length))
    
    # Loop to create sequences
    for i in range(n_seq):
        idx = i * stride
        
        # --- THIS IS THE FIX ---
        # Input sequence
        x_seq[i] = x[idx:idx + seq_length]
        
        # Target sequence is the LAST `pred_length` days OF the input sequence
        y_seq[i] = y[idx + seq_length - pred_length : idx + seq_length]
        
        # Store other metadata
        date_seq[i, :, 0] = dates[idx:idx + seq_length]
        in_org_seq[i] = in_org[idx:idx + seq_length]
        wteq_seq[i] = wteq[idx + seq_length - pred_length : idx + seq_length]
    
    return x_seq, y_seq, date_seq, in_org_seq, wteq_seq


# ==============================================================================
#  CORRECTED DATASET CLASS
# ==============================================================================

class TemporalSnotelDataset(Dataset):
    """
    CORRECTED Dataset for regional SNOTEL data.
    - Implements GLOBAL normalization.
    - Implements RECONSTRUCTION task (target overlaps).
    """
    def __init__(self, basins, path='../data', seq_length=365, period='train',
                 stride=5, pred_length=15, train_ratio=0.7, val_ratio=0.15,
                 test_ratio=0.15, means=None, stds=None, metadata=None):
        
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("Ratios must sum to 1.0")
        
        self.basins = basins
        self.path = path
        self.seq_length = seq_length
        self.period = period
        self.stride = stride
        self.pred_length = pred_length
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.means = means
        self.stds = stds
        self.metadata = metadata or {}
        
        self._load_data()
    
    def _load_data(self):
        # --- THIS IS THE FIX ---
        # Step 1: Compute GLOBAL normalization stats if this is the training set
        if self.period == 'train' and (self.means is None or self.stds is None):
            self._compute_global_normalization()
        
        # Step 2: Process all basins using the (now guaranteed) global stats
        all_data = []
        print(f"Processing {len(self.basins)} basins for the '{self.period}' period...")
        for station_id, basin in enumerate(tqdm(self.basins)):
            try:
                data = self._process_basin(basin, station_id)
                if data is not None:
                    all_data.append(data)
            except Exception as e:
                print(f"Error processing basin {basin}: {e}")
        
        # Step 3: Concatenate all processed data
        if not all_data:
            self._init_empty()
        else:
            self._concatenate_data(all_data)

    def _compute_global_normalization(self):
        """CORRECTED: Computes normalization stats from ALL training data."""
        print("Computing global normalization statistics...")
        all_train_dfs = []
        for basin in tqdm(self.basins, desc="Reading training data for normalization"):
            try:
                df = load_forcing(f'{self.path}/snotel_raw/{basin}.zarr')
                train_len = int(len(df) * self.train_ratio)
                all_train_dfs.append(df.iloc[:train_len])
            except Exception:
                continue
        
        if not all_train_dfs:
            raise ValueError("No training data found to compute normalization stats.")
        
        # Combine all training data into one big dataframe
        combined_df = pd.concat(all_train_dfs, ignore_index=True)
        
        # Calculate stats and store them
        self.means = combined_df.mean().to_dict()
        self.stds = combined_df.std().replace(0, 1).to_dict()
        print(f"Global stats computed from {len(combined_df)} total timesteps.")
    
    def _process_basin(self, basin, station_id):
        df = load_forcing(f'{self.path}/snotel_raw/{basin}.zarr')
        if len(df) < self.seq_length:
            return None
            
        # Temporal split
        total = len(df)
        train_end = int(total * self.train_ratio)
        val_end = train_end + int(total * self.val_ratio)
        
        if self.period == 'train':
            df_period = df.iloc[:train_end]
        elif self.period == 'val':
            df_period = df.iloc[train_end:val_end]
        else: # test
            df_period = df.iloc[val_end:]
        
        if len(df_period) < self.seq_length:
            return None
        
        # Prepare data columns for normalization and reshaping
        x_data = np.column_stack([df_period.PRCPSA, df_period.TMAX, df_period.TMIN, df_period.TAVG])
        y_data = df_period.WTEQ.values
        dates = pd.to_datetime(df_period.index).dayofyear.values
        in_org = np.column_stack([df_period.PRCPSA, df_period.TAVG])
        wteq = df_period.WTEQ.values
        
        # Normalize data using global stats
        x_norm = self._normalize(x_data, 'input')
        y_norm = self._normalize(y_data, 'output')

        # Reshape into sequences using the CORRECTED function
        x_seq, y_seq, date_seq, in_org_seq, wteq_seq = reshape_sequences(
            x_norm, y_norm, self.seq_length, dates, in_org, wteq,
            self.stride, self.pred_length
        )
        
        if x_seq.shape[0] == 0:
            return None
        
        # Prepare static features and station IDs
        n_seq = len(x_seq)
        station_ids_arr = np.full(n_seq, station_id, dtype=np.int64)
        lat = self.metadata.get(basin, {}).get('latitude', 0.0)
        elev = self.metadata.get(basin, {}).get('elevation', 0.0)
        statics_arr = np.tile([lat, elev], (n_seq, 1))
        
        return {
            'x': x_seq, 'y': y_seq, 'dates': date_seq, 'in_org': in_org_seq,
            'wteq': wteq_seq, 'station_ids': station_ids_arr, 'statics': statics_arr
        }

    def _normalize(self, data, variable):
        if self.means is None or self.stds is None:
            raise RuntimeError("Normalization stats have not been computed or provided.")
            
        if variable == 'input':
            means = np.array([self.means['PRCPSA'], self.means['TMAX'], self.means['TMIN'], self.means['TAVG']])
            stds = np.array([self.stds['PRCPSA'], self.stds['TMAX'], self.stds['TMIN'], self.stds['TAVG']])
            return (data - means) / stds
        elif variable == 'output':
            return (data - self.means['WTEQ']) / self.stds['WTEQ']

    def _concatenate_data(self, all_data):
        self.x = torch.from_numpy(np.concatenate([d['x'] for d in all_data])).float()
        self.y = torch.from_numpy(np.concatenate([d['y'] for d in all_data])).float()
        self.dates = torch.from_numpy(np.concatenate([d['dates'] for d in all_data])).float()
        self.in_org = torch.from_numpy(np.concatenate([d['in_org'] for d in all_data])).float()
        self.wteq = torch.from_numpy(np.concatenate([d['wteq'] for d in all_data])).float()
        self.station_ids = torch.from_numpy(np.concatenate([d['station_ids'] for d in all_data])).long()
        self.statics = torch.from_numpy(np.concatenate([d['statics'] for d in all_data])).float()

    def _init_empty(self):
        self.x = torch.empty(0, self.seq_length, 4).float()
        self.y = torch.empty(0, self.pred_length).float()
        self.dates = torch.empty(0, self.seq_length, 1).float()
        self.in_org = torch.empty(0, self.seq_length, 2).float()
        self.wteq = torch.empty(0, self.pred_length).float()
        self.station_ids = torch.empty(0).long()
        self.statics = torch.empty(0, 2).float()
    
    def __len__(self):
        return len(self.x)
    
    def __getitem__(self, idx):
        return (self.x[idx], self.y[idx], self.station_ids[idx],
                self.dates[idx], self.in_org[idx], self.wteq[idx],
                self.statics[idx])
    
    def get_means(self):
        return self.means
    
    def get_stds(self):
        return self.stds
