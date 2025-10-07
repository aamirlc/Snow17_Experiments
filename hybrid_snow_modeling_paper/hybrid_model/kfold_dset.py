import torch
import os
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
import xarray as xr

DEVICE = torch.device("cuda:7" if torch.cuda.is_available() else "cpu")

def load_forcing(path):
    """Load forcing data from zarr file."""
    ds = xr.open_zarr(path)
    df = ds.to_dataframe()
    df = df.dropna()
    df.WTEQ = df.WTEQ * 1000
    df.PRCPSA = df.PRCPSA * 1000
    return df

def reshape_data(x, y, seq_length, date_array, in_org, wteq, stride=5, pred_length=15):
    """
    Reshape data into sequences for LSTM.
    
    Args:
        x: Normalized features (n_samples, n_features)
        y: Normalized targets (n_samples, 1)
        seq_length: Length of input sequences
        date_array: Date array (n_samples, 1)
        in_org: Unnormalized [precip, temp] (n_samples, 2)
        wteq: Unnormalized SWE (n_samples, 1)
        stride: Stride for windowing
        pred_length: Prediction horizon
    """
    num_samples, num_features = x.shape
    n_sequences = (num_samples - seq_length - pred_length) // stride + 1
    
    if n_sequences <= 0:
        return (np.zeros((0, seq_length, num_features)),
                np.zeros((0, pred_length)),
                np.zeros((0, seq_length, 1)),
                np.zeros((0, seq_length, 2)),
                np.zeros((0, pred_length)))
    
    x_new = np.zeros((n_sequences, seq_length, num_features))
    y_new = np.zeros((n_sequences, pred_length))
    dates_new = np.zeros((n_sequences, seq_length, 1))
    in_org_new = np.zeros((n_sequences, seq_length, 2))
    wteq_new = np.zeros((n_sequences, pred_length))
    
    for i, idx in enumerate(range(0, num_samples - seq_length - pred_length, stride)):
        x_new[i, :, :] = x[idx:idx + seq_length, :]
        dates_new[i, :, 0] = date_array[idx:idx + seq_length, 0]
        in_org_new[i, :, :] = in_org[idx:idx + seq_length, :]
        
        y_slice = y[idx + seq_length:idx + seq_length + pred_length, 0]
        wteq_slice = wteq[idx + seq_length:idx + seq_length + pred_length, 0]
        
        y_new[i, :len(y_slice)] = y_slice
        wteq_new[i, :len(wteq_slice)] = wteq_slice
    
    return x_new, y_new, dates_new, in_org_new, wteq_new


class TemporalRegionalDataset(Dataset):
    """
    Dataset for temporal regional training.
    Combines all sites but splits each site's data temporally.
    """
    def __init__(self, basins, path='../data', seq_length=365, period='train', stride=5, pred_length=15,
                 train_ratio=0.6, val_ratio=0.2, test_ratio=0.2,
                 dates=None, means=None, stds=None, metadata=None):
        
        # Validate ratios
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
        
        self.basins = basins
        self.path = path
        self.seq_length = seq_length
        self.period = period
        self.dates = dates
        self.stride = stride
        self.pred_length = pred_length
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.means = means
        self.stds = stds
        self.metadata = metadata
        
        # Load data with temporal splitting for all sites
        self.x, self.y, self.station_ids, self.date_array, self.in_org, self.wteq, self.statics = self._load_and_split_data()
        self.n_samples = self.x.shape[0] if self.x.shape[0] > 0 else 0
    
    def __len__(self):
        return self.n_samples
        
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx], self.station_ids[idx], self.date_array[idx], self.in_org[idx], self.wteq[idx], self.statics[idx]
    
    def _load_and_split_data(self):
        """Load data with temporal splitting for all basins combined."""
        
        all_x, all_y, all_station_ids, all_date_array, all_in_org, all_wteq, all_statics = [], [], [], [], [], [], []
        
        # First pass: collect all training data to compute normalization stats
        if self.means is None or self.stds is None:
            print("Computing normalization statistics from all training data...")
            all_train_data = []
            
            for basin in self.basins:
                file_path = os.path.join(f'{self.path}/snotel_raw/{basin}.zarr')
                try:
                    df = load_forcing(file_path)
                    if len(df) > 0:
                        train_len = int(len(df) * self.train_ratio)
                        train_df = df.iloc[:train_len]
                        if len(train_df) > 0:
                            all_train_data.append(train_df)
                except Exception as e:
                    print(f"Error loading {basin} for normalization: {e}")
                    continue
            
            if all_train_data:
                combined_train_df = pd.concat(all_train_data, ignore_index=True)
                self.means = combined_train_df.mean()
                self.stds = combined_train_df.std()
                self.stds = self.stds.replace(0, 1)
                print(f"Normalization computed from {len(combined_train_df)} training samples across {len(all_train_data)} sites")
            else:
                raise ValueError("No training data found for normalization")
        
        # Second pass: process each site with temporal splitting
        sites_processed = 0
        sites_skipped = 0
        
        for station_id, basin in enumerate(self.basins):
            file_path = os.path.join(f'{self.path}/snotel_raw/{basin}.zarr')
            
            try:
                df = load_forcing(file_path)
            except Exception as e:
                print(f"Error loading data for basin {basin}: {e}")
                sites_skipped += 1
                continue
            
            if len(df) == 0:
                sites_skipped += 1
                continue
            
            # Get metadata
            if self.metadata and basin in self.metadata:
                latitude = self.metadata[basin]['latitude']
                elevation = self.metadata[basin]['elevation']
            else:
                latitude, elevation = 0.0, 0.0
            
            static_features = np.array([latitude, elevation])
            
            # Temporal splitting
            total_len = len(df)
            train_len = int(total_len * self.train_ratio)
            val_len = int(total_len * self.val_ratio)
            
            if self.period == 'train':
                df_split = df.iloc[:train_len]
            elif self.period == 'val':
                df_split = df.iloc[train_len:train_len + val_len]
            elif self.period == 'test':
                df_split = df.iloc[train_len + val_len:]
            else:
                raise ValueError("Invalid period specified. Use 'train', 'val', or 'test'.")
            
            if len(df_split) < self.seq_length + self.pred_length:
                sites_skipped += 1
                continue
            
            # Prepare data arrays
            try:
                # Normalized inputs for LSTM
                x_data = np.array([df_split.PRCPSA.values, df_split.TMAX.values, 
                                  df_split.TMIN.values, df_split.TAVG.values]).T
                x_norm = self._normalize(x_data, 'input')
                
                # Normalized targets
                y_data = np.array([df_split.WTEQ.values]).T
                y_norm = self._normalize(y_data, 'output')
                
                # Dates
                date_array = np.array([df_split.index.values], dtype='datetime64[ns]').T
                # Convert to julian day immediately to avoid large integers
                dates_pd = pd.to_datetime(date_array.flatten())
                jday_array = dates_pd.dayofyear.values.reshape(-1, 1).astype(np.float32)
                
                # Unnormalized inputs for physics model
                in_org = np.array([df_split.PRCPSA.values, df_split.TAVG.values]).T
                
                # Unnormalized SWE
                wteq = np.array([df_split.WTEQ.values]).T
                
                # Validate data before reshaping
                if in_org[:, 1].min() < -100 or in_org[:, 1].max() > 100:
                    print(f"Skipping basin {basin}: unrealistic temp range [{in_org[:, 1].min():.2f}, {in_org[:, 1].max():.2f}]")
                    sites_skipped += 1
                    continue
                
                # Reshape into sequences
                x_split, y_split, date_array_split, in_org_split, wteq_split = reshape_data(
                    x_norm, y_norm, self.seq_length, jday_array, in_org, wteq, self.stride, self.pred_length
                )
                
                if x_split.shape[0] == 0:
                    sites_skipped += 1
                    continue
                
                # Validate reshaped data
                temp_min = in_org_split[:, :, 1].min()
                temp_max = in_org_split[:, :, 1].max()
                
                if temp_min < -100 or temp_max > 100:
                    print(f"Skipping basin {basin}: corrupted after reshape, temp [{temp_min:.2f}, {temp_max:.2f}]")
                    sites_skipped += 1
                    continue
                
                # Station IDs and static features
                station_ids_split = np.full((x_split.shape[0],), station_id, dtype=np.int64)
                static_split = np.tile(static_features, (x_split.shape[0], 1))
                
                # Append validated data
                all_x.append(x_split)
                all_y.append(y_split)
                all_station_ids.append(station_ids_split)
                all_date_array.append(date_array_split)
                all_in_org.append(in_org_split)
                all_wteq.append(wteq_split)
                all_statics.append(static_split)
                
                sites_processed += 1
                
            except Exception as e:
                print(f"Error processing basin {basin}: {e}")
                sites_skipped += 1
                continue
        
        print(f"Successfully processed {sites_processed}/{len(self.basins)} sites for {self.period} period")
        if sites_skipped > 0:
            print(f"Skipped {sites_skipped} sites due to errors or insufficient data")
        
        # Combine data from all basins
        if len(all_x) == 0:
            return (torch.empty(0, self.seq_length, 4).float(),
                   torch.empty(0, self.pred_length).float(),
                   torch.empty(0).long(),
                   torch.empty(0, self.seq_length, 1).float(),
                   torch.empty(0, self.seq_length, 2).float(),
                   torch.empty(0, self.pred_length).float(),
                   torch.empty(0, 2).float())
        
        x_all = np.concatenate(all_x, axis=0)
        y_all = np.concatenate(all_y, axis=0)
        station_ids_all = np.concatenate(all_station_ids, axis=0)
        date_array_all = np.concatenate(all_date_array, axis=0)
        in_org_all = np.concatenate(all_in_org, axis=0)
        wteq_all = np.concatenate(all_wteq, axis=0)
        statics_all = np.concatenate(all_statics, axis=0)
        
        # Final validation
        temp_min = in_org_all[:, :, 1].min()
        temp_max = in_org_all[:, :, 1].max()
        print(f"\n[FINAL CHECK] After concatenating all basins:")
        print(f"  in_org_all shape: {in_org_all.shape}")
        print(f"  Precip range: [{in_org_all[:, :, 0].min():.2f}, {in_org_all[:, :, 0].max():.2f}]")
        print(f"  Temp range: [{temp_min:.2f}, {temp_max:.2f}]")
        
        if temp_min < -100 or temp_max > 100:
            raise ValueError(f"Final data still has unrealistic temperatures: [{temp_min:.2f}, {temp_max:.2f}]")
        
        return (
            torch.from_numpy(x_all).float(), 
            torch.from_numpy(y_all).float(), 
            torch.from_numpy(station_ids_all).long(), 
            torch.from_numpy(date_array_all).float(), 
            torch.from_numpy(in_org_all).float(), 
            torch.from_numpy(wteq_all).float(), 
            torch.from_numpy(statics_all).float()
        )
    
    def _normalize(self, feature, variable):
        """Normalize the data using the means and stds."""
        if variable == 'input':
            means = np.array([self.means.PRCPSA, self.means.TMAX, self.means.TMIN, self.means.TAVG])
            stds = np.array([self.stds.PRCPSA, self.stds.TMAX, self.stds.TMIN, self.stds.TAVG])
            stds = np.where(stds == 0, 1, stds)
            feature = (feature - means) / stds
        elif variable == 'output':
            mean = self.means.WTEQ
            std = self.stds.WTEQ
            std = 1 if std == 0 else std
            feature = (feature - mean) / std
        else:
            raise ValueError('variable must be input or output')
        
        return feature
        
    def get_means(self):
        """Return the means of the input features."""
        return self.means
        
    def get_stds(self):
        """Return the stds of the input features."""
        return self.stds