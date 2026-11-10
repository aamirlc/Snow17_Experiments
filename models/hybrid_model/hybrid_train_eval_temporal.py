import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import pickle
import xarray as xr
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
import torch.nn.functional as F

from tqdm import tqdm

from utils import compute_static_stats


def load_forcing(path):
    """Load forcing data from zarr file."""
    ds = xr.open_zarr(path)
    df = ds.to_dataframe().dropna()
    df.WTEQ = df.WTEQ * 1000
    df.PRCPSA = df.PRCPSA * 1000
    return df


def reshape_sequences(x, y, seq_length, date_array, full_date_array, in_org, wteq, stride=5, pred_length=15):
    """
    Returns:
        x_seq: (n_seq, seq_length, 4) - normalized [precip, tmax, tmin, tavg]
        y_seq: (n_seq, pred_length) - normalized SWE for LAST pred_length days
        date_seq: (n_seq, seq_length, 1) - dates
        full_date_seq: (n_seq, seq_length) - full datetime objects
        in_org_seq: (n_seq, seq_length, 2) - unnormalized [precip, tavg]
        wteq_seq: (n_seq, pred_length) - unnormalized SWE for LAST pred_length days
    """
    n_samples = len(x)
    n_seq = (n_samples - seq_length) // stride + 1
    
    if n_seq <= 0:
        # --- MODIFIED TUPLE TO INCLUDE full_date_seq ---
        return tuple(np.zeros((0,) + shape) for shape in [
            (seq_length, 4), (pred_length,), (seq_length, 1),
            (seq_length,), # Shape for full_date_seq
            (seq_length, 2), (pred_length,)
        ])
    
    x_seq = np.zeros((n_seq, seq_length, 4))
    y_seq = np.zeros((n_seq, pred_length))
    date_seq = np.zeros((n_seq, seq_length, 1))
    full_date_seq = np.empty((n_seq, seq_length), dtype='datetime64[ns]') # <-- ADDED
    in_org_seq = np.zeros((n_seq, seq_length, 2))
    wteq_seq = np.zeros((n_seq, pred_length))
    
    # range(n_seq) (not range(0, n_samples - seq_length, stride)): the latter
    # yields one window fewer than n_seq whenever (n_samples - seq_length) is a
    # multiple of stride, leaving an all-zero window in the arrays.
    for i in range(n_seq):
        idx = i * stride
        x_seq[i] = x[idx:idx + seq_length]
        date_seq[i, :, 0] = date_array[idx:idx + seq_length]
        full_date_seq[i] = full_date_array[idx:idx + seq_length] # <-- ADDED
        in_org_seq[i] = in_org[idx:idx + seq_length]
        
        y_seq[i] = y[idx + seq_length - pred_length:idx + seq_length]
        wteq_seq[i] = wteq[idx + seq_length - pred_length:idx + seq_length]
    
    return x_seq, y_seq, date_seq, full_date_seq, in_org_seq, wteq_seq


class TemporalRegionalDataset(Dataset):
    """Dataset matching the working train/eval functions."""
    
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
        if self.means is None or self.stds is None:
            self._compute_normalization()
        
        all_data = []
        skipped = 0
        
        for station_id, basin in enumerate(self.basins):
            try:
                data = self._process_basin(basin, station_id)
                if data is not None:
                    all_data.append(data)
                else:
                    skipped += 1
            except Exception as e:
                print(f"Error: {basin}: {e}")
                skipped += 1
        
        print(f"Loaded {len(all_data)}/{len(self.basins)} basins ({skipped} skipped)")
        
        if not all_data:
            self._init_empty()
        else:
            self._concatenate_data(all_data)
    
    def _compute_normalization(self):
        print("Computing normalization...")
        all_train = []
        for basin in self.basins:
            try:
                df = load_forcing(f'{self.path}/snotel_raw/{basin}.zarr')
                train_len = int(len(df) * self.train_ratio)
                all_train.append(df.iloc[:train_len])
            except:
                continue
        
        if not all_train:
            raise ValueError("No training data")
        
        combined = pd.concat(all_train, ignore_index=True)
        self.means = combined.mean()
        self.stds = combined.std().replace(0, 1)
        print(f"Stats from {len(combined)} samples, {len(all_train)} sites")
    
    def _process_basin(self, basin, station_id):
        df = load_forcing(f'{self.path}/snotel_raw/{basin}.zarr')
        if len(df) < self.seq_length:
            return None
        
        lat = self.metadata.get(basin, {}).get('latitude', 0.0)
        elev = self.metadata.get(basin, {}).get('elevation', 0.0)
        
        # Temporal split
        total = len(df)
        train_end = int(total * self.train_ratio)
        val_end = train_end + int(total * self.val_ratio)
        
        if self.period == 'train':
            df = df.iloc[:train_end]
        elif self.period == 'val':
            df = df.iloc[train_end:val_end]
        elif self.period == 'test':
            df = df.iloc[val_end:]
        
        if len(df) < self.seq_length:
            return None
        
        # Prepare data
        x = np.column_stack([df.PRCPSA, df.TMAX, df.TMIN, df.TAVG])
        y = df.WTEQ.values
        dates = pd.to_datetime(df.index).dayofyear.values.astype(np.float32)
        full_dates = df.index.values # <-- ADDED
        in_org = np.column_stack([df.PRCPSA, df.TAVG])
        wteq = df.WTEQ.values
        
        # Normalize
        x_norm = self._normalize(x, 'input')
        y_norm = self._normalize(y, 'output')
        
        if np.isnan(x_norm).any() or np.isinf(x_norm).any():
            return None
        
        if in_org[:, 1].min() < -100 or in_org[:, 1].max() > 100:
            return None
        
        # Reshape
        x_seq, y_seq, date_seq, full_date_seq, in_org_seq, wteq_seq = reshape_sequences( # <-- MODIFIED
            x_norm, y_norm, self.seq_length, dates, full_dates, in_org, wteq, # <-- MODIFIED
            self.stride, self.pred_length
        )
        
        if len(x_seq) == 0:
            return None
        
        if in_org_seq[:, :, 1].min() < -100 or in_org_seq[:, :, 1].max() > 100:
            return None
        
        n_seq = len(x_seq)
        station_ids = np.full(n_seq, station_id, dtype=np.int64)
        statics = np.tile([lat, elev], (n_seq, 1))
        
        return {
            'x': x_seq, 'y': y_seq, 'dates': date_seq,
            'full_dates': full_date_seq, # <-- ADDED
            'in_org': in_org_seq, 'wteq': wteq_seq,
            'station_ids': station_ids, 'statics': statics
        }
    
    def _normalize(self, data, variable):
        if variable == 'input':
            means = np.array([self.means.PRCPSA, self.means.TMAX,
                            self.means.TMIN, self.means.TAVG])
            stds = np.array([self.stds.PRCPSA, self.stds.TMAX,
                           self.stds.TMIN, self.stds.TAVG])
            return (data - means) / stds
        elif variable == 'output':
            return (data - self.means.WTEQ) / self.stds.WTEQ
    
    def _concatenate_data(self, all_data):
        self.x = torch.from_numpy(np.concatenate([d['x'] for d in all_data])).float()
        self.y = torch.from_numpy(np.concatenate([d['y'] for d in all_data])).float()
        self.dates = torch.from_numpy(np.concatenate([d['dates'] for d in all_data])).float()
        self.in_org = torch.from_numpy(np.concatenate([d['in_org'] for d in all_data])).float()
        self.wteq = torch.from_numpy(np.concatenate([d['wteq'] for d in all_data])).float()
        self.station_ids = torch.from_numpy(np.concatenate([d['station_ids'] for d in all_data])).long()
        self.statics = torch.from_numpy(np.concatenate([d['statics'] for d in all_data])).float()
        self.full_dates = np.concatenate([d['full_dates'] for d in all_data]) # <-- ADDED
    
    def _init_empty(self):
        self.x = torch.empty(0, self.seq_length, 4).float()
        self.y = torch.empty(0, self.pred_length).float()
        self.dates = torch.empty(0, self.seq_length, 1).float()
        self.in_org = torch.empty(0, self.seq_length, 2).float()
        self.wteq = torch.empty(0, self.pred_length).float()
        self.station_ids = torch.empty(0).long()
        self.statics = torch.empty(0, 2).float()
        self.full_dates = np.empty((0, self.seq_length), dtype='datetime64[ns]') # <-- ADDED
    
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


def train_regional_model(model_class, 
                        all_sites, 
                        metadata, 
                        snow_model,
                        param_limits, 
                        epochs, 
                        data_path='../data',
                        temporal_split=(0.7, 0.15, 0.15), 
                        batch_size=1024,
                        learning_rate=0.001, 
                        model_args=None,
                        save_path="../results", 
                        experiment_name="regional",
                        pred_length=15, 
                        patience=15, 
                        device="cuda:7", 
                        seed=None,
                        train_fn=None, 
                        eval_fn=None,
                        use_statics=True):
    """
    Train regional model using the train and eval functions from hybrid_train_eval_spatial.py
    
    Args:
        train_fn: train() function from hybrid_train_eval_spatial.py
        eval_fn: eval() from the same file as train_fn
        use_statics: if True the LSTM also receives latitude/elevation, normalized
            with the training-site mean/std (SNOW-17 always gets the raw values)
    """
    os.makedirs(save_path, exist_ok=True)
    
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    print(f"\n{'='*80}")
    print(f"Experiment: {experiment_name}, Seed: {seed}, Device: {device}")
    print(f"Sites: {len(all_sites)}, Split: {temporal_split}")
    print(f"{'='*80}\n")
    
    # Create datasets
    train_ds = TemporalRegionalDataset(
        all_sites, data_path, period='train',
        train_ratio=temporal_split[0], val_ratio=temporal_split[1],
        test_ratio=temporal_split[2], pred_length=pred_length, metadata=metadata
    )
    
    val_ds = TemporalRegionalDataset(
        all_sites, data_path, period='val',
        train_ratio=temporal_split[0], val_ratio=temporal_split[1],
        test_ratio=temporal_split[2], pred_length=pred_length,
        means=train_ds.get_means(), stds=train_ds.get_stds(), metadata=metadata
    )
    
    test_ds = TemporalRegionalDataset(
        all_sites, data_path, period='test',
        train_ratio=temporal_split[0], val_ratio=temporal_split[1],
        test_ratio=temporal_split[2], pred_length=pred_length,
        means=train_ds.get_means(), stds=train_ds.get_stds(), metadata=metadata
    )
    
    print(f"Datasets: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}\n")
    
    if len(train_ds) == 0:
        raise ValueError("Empty dataset")
    
    # Dataloaders
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    # Model
    static_stats = compute_static_stats(train_ds.statics) if use_statics else None
    model = model_class(**{**model_args, 'static_size': 2 if use_statics else 0}).to(device)
    optimizer = Adam(model.parameters(), lr=learning_rate)
    
    print(f"Model: {sum(p.numel() for p in model.parameters())} params\n")
    
    # Training
    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    best_epoch = -1
    counter = 0
    
    for epoch in range(epochs):
        train_loss = train_fn(model, optimizer, train_loader, snow_model,
                             param_limits, pred_length, device,
                             use_statics=use_statics, static_stats=static_stats)
        val_loss, _, _, _, _ = eval_fn(model, optimizer, val_loader, snow_model,
                                       param_limits, pred_length, device,
                                       use_statics=use_statics, static_stats=static_stats)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        print(f"Epoch {epoch+1:3d}/{epochs} - Train: {train_loss:.6f}, Val: {val_loss:.6f}", end="")
        
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            counter = 0
            torch.save(model.state_dict(), f"{save_path}/{experiment_name}_best.pth")
            if static_stats is not None:
                torch.save(static_stats, f"{save_path}/{experiment_name}_static_stats.pt")
            print(" ★")
        else:
            counter += 1
            print(f" ({counter}/{patience})")
            if counter >= patience:
                print("Early stopping")
                break
    
    # Test
    model.load_state_dict(torch.load(f"{save_path}/{experiment_name}_best.pth"))
    test_loss, test_obs, test_preds, _, _ = eval_fn(model, optimizer, test_loader,
                                                     snow_model, param_limits,
                                                     pred_length, device,
                                                     use_statics=use_statics,
                                                     static_stats=static_stats)
    
    print(f"\nBest: Epoch {best_epoch+1}, Val: {best_val_loss:.6f}, Test: {test_loss:.6f}\n")
    
    # Save
    np.savez(f"{save_path}/{experiment_name}_results.npz",
            obs=test_obs, preds=test_preds, test_loss=test_loss)
    
    pd.DataFrame({'epoch': range(1, len(train_losses)+1),
                 'train_loss': train_losses,
                 'val_loss': val_losses}).to_csv(
        f"{save_path}/{experiment_name}_losses.csv", index=False)
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train')
    plt.plot(val_losses, label='Val')
    plt.axvline(best_epoch, color='r', linestyle='--', label=f'Best ({best_epoch+1})')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(f"{save_path}/{experiment_name}_curves.png", dpi=150)
    plt.close()
    
    return {
        'experiment_name': experiment_name,
        'seed': seed,
        'use_statics': use_statics,
        'best_epoch': best_epoch + 1,
        'best_val_loss': best_val_loss,
        'test_loss': test_loss,
        'total_epochs': len(train_losses)
    }