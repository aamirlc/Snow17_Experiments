#!/usr/bin/env python3
"""
MC-LSTM SNOTEL Dataset with Proper Normalization

Key requirements for MC-LSTM:
1. Mass input (PRCPSA) should NOT be normalized - keep in mm
2. Target (WTEQ) should NOT be normalized - keep in mm  
3. Only auxiliary inputs (temperatures) should be normalized
4. Static features (elevation, latitude) can be normalized

This ensures mass conservation properties are preserved.
"""

import torch
from torch.utils.data import Dataset
import os
import numpy as np
import pandas as pd
import xarray as xr
from datetime import datetime, timedelta

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def load_forcing_mclstm(path):
    """Load forcing data from zarr file for MC-LSTM (no mass normalization)"""
    ds = xr.open_zarr(path)
    df = ds.to_dataframe()
    df = df.dropna()
    
    # Convert to mm (but don't normalize yet)
    df.WTEQ = df.WTEQ * 1000      # Convert to mm - target (not normalized)
    df.PRCPSA = df.PRCPSA * 1000  # Convert to mm - mass input (not normalized)
    
    return df

def reshape_data_mclstm(mass_input, aux_input, target, seq_length, date_array, 
                       stride=5, pred_length=15):
    """
    Reshape data for MC-LSTM with proper separation of mass/auxiliary inputs
    
    Args:
        mass_input: [n_samples, 1] - PRCPSA (not normalized)
        aux_input: [n_samples, n_aux] - normalized auxiliary features
        target: [n_samples, 1] - WTEQ (not normalized)
        seq_length: sequence length for LSTM
        date_array: dates
        stride: stride between samples
        pred_length: prediction horizon
    """
    
    num_samples = mass_input.shape[0]
    
    # Initialize output arrays
    n_sequences = ((num_samples - seq_length) // stride + 1)
    
    mass_sequences = np.zeros((n_sequences, seq_length, 1))
    aux_sequences = np.zeros((n_sequences, seq_length, aux_input.shape[1]))
    target_sequences = np.zeros((n_sequences, pred_length))
    date_sequences = np.zeros((n_sequences, seq_length, 1))
    
    for i, idx in enumerate(range(0, num_samples - seq_length - pred_length, stride)):
        if i >= n_sequences:
            break
            
        # Mass input sequence (not normalized)
        mass_sequences[i, :, :] = mass_input[idx:idx + seq_length, :]
        
        # Auxiliary input sequence (normalized)  
        aux_sequences[i, :, :] = aux_input[idx:idx + seq_length, :]
        
        # Date sequence
        date_sequences[i, :] = date_array[idx:idx + seq_length, :]
        
        # Target sequence (not normalized)
        target_slice = target[idx + seq_length:idx + seq_length + pred_length, 0]
        
        if len(target_slice) < pred_length:
            target_sequences[i, :len(target_slice)] = target_slice
        else:
            target_sequences[i, :] = target_slice
    
    return mass_sequences, aux_sequences, target_sequences, date_sequences

class MCLSTMSnotelDataset(Dataset):
    """
    SNOTEL Dataset specifically designed for MC-LSTM
    
    Key features:
    - Mass input (PRCPSA) is NOT normalized (preserves mass conservation)
    - Target (WTEQ) is NOT normalized  
    - Only auxiliary inputs (temperatures) are normalized
    - Static features are normalized separately
    """
    
    def __init__(self, basins, path='../data', seq_length=365, period='train', 
                 stride=5, pred_length=15, train_ratio=0.6, val_ratio=0.2, 
                 test_ratio=0.2, metadata=None, normalization_stats=None):
        
        # Validate ratios
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
        
        self.basins = basins
        self.path = path
        self.seq_length = seq_length
        self.period = period
        self.stride = stride
        self.pred_length = pred_length
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.metadata = metadata or {}
        
        # Normalization stats (only for auxiliary inputs)
        self.normalization_stats = normalization_stats
        self.temp_means = None
        self.temp_stds = None
        self.static_means = None
        self.static_stds = None
        
        print(f"Creating MC-LSTM dataset for period: {period}")
        print(f"Mass conservation mode: PRCPSA and WTEQ NOT normalized")
        
        # Load and process data
        self.data = self._load_and_process_data()
        self.n_samples = len(self.data['mass_input']) if len(self.data['mass_input']) > 0 else 0
        
        print(f"✅ MC-LSTM dataset created: {self.n_samples:,} samples")
        
    def __len__(self):
        return self.n_samples
        
    def __getitem__(self, idx):
        return (
            self.data['mass_input'][idx],      # [seq_len, 1] - PRCPSA (not normalized)
            self.data['aux_input'][idx],       # [seq_len, n_aux] - temperatures (normalized)
            self.data['target'][idx],          # [pred_length] - WTEQ (not normalized)
            self.data['station_ids'][idx],     # Station ID
            self.data['dates'][idx],           # [seq_len, 1] - dates
            self.data['static_features'][idx]  # [n_static] - elevation, latitude (normalized)
        )
    
    def _load_and_process_data(self):
        """Load and process data with proper MC-LSTM normalization"""
        
        all_mass_input = []
        all_aux_input = []
        all_targets = []
        all_station_ids = []
        all_dates = []
        all_static_features = []
        
        # First pass: collect normalization statistics from training data
        if self.normalization_stats is None:
            print("Computing normalization statistics from training data...")
            self._compute_normalization_stats()
        else:
            self.temp_means = self.normalization_stats['temp_means']
            self.temp_stds = self.normalization_stats['temp_stds'] 
            self.static_means = self.normalization_stats['static_means']
            self.static_stds = self.normalization_stats['static_stds']
        
        # Second pass: process each basin
        for station_id, basin in enumerate(self.basins):
            file_path = os.path.join(f'{self.path}/snotel_raw/{basin}.zarr')
            
            try:
                df = load_forcing_mclstm(file_path)
            except Exception as e:
                print(f"Error loading data for basin {basin}: {e}")
                continue
            
            if len(df) == 0:
                continue
            
            # Get static features
            if basin in self.metadata:
                latitude = self.metadata[basin]['latitude']
                elevation = self.metadata[basin]['elevation']
            else:
                latitude, elevation = 0.0, 0.0
            
            # Normalize static features
            static_raw = np.array([latitude, elevation])
            static_normalized = (static_raw - self.static_means) / (self.static_stds + 1e-8)
            
            # Temporal splitting
            total_len = len(df)
            train_len = int(total_len * self.train_ratio)
            val_len = int(total_len * self.val_ratio)
            
            # Split data temporally
            if self.period == 'train':
                df_split = df.iloc[:train_len]
            elif self.period == 'val':
                df_split = df.iloc[train_len:train_len + val_len]
            elif self.period == 'test':
                df_split = df.iloc[train_len + val_len:]
            else:
                raise ValueError("Invalid period. Use 'train', 'val', or 'test'.")
            
            if len(df_split) < self.seq_length + self.pred_length:
                continue
            
            # Prepare inputs with proper normalization
            
            # Mass input: PRCPSA (NOT normalized - keep in mm)
            mass_input = np.array([df_split.PRCPSA.values]).T  # [n_samples, 1]
            
            # Auxiliary inputs: temperatures (normalized)
            temp_raw = np.array([
                df_split.TMAX.values, 
                df_split.TMIN.values, 
                df_split.TAVG.values
            ]).T  # [n_samples, 3]
            
            aux_input = (temp_raw - self.temp_means) / (self.temp_stds + 1e-8)
            
            # Target: WTEQ (NOT normalized - keep in mm)
            target = np.array([df_split.WTEQ.values]).T  # [n_samples, 1]
            
            # Dates
            dates = np.array([df_split.index.values]).T
            
            # Reshape for sequences
            try:
                mass_seq, aux_seq, target_seq, date_seq = reshape_data_mclstm(
                    mass_input=mass_input,
                    aux_input=aux_input,
                    target=target,
                    seq_length=self.seq_length,
                    date_array=dates,
                    stride=self.stride,
                    pred_length=self.pred_length
                )
                
                if mass_seq.shape[0] == 0:
                    continue
                
                # Store data
                n_sequences = mass_seq.shape[0]
                station_ids = np.full((n_sequences,), station_id)
                static_features = np.tile(static_normalized, (n_sequences, 1))
                
                all_mass_input.append(mass_seq)
                all_aux_input.append(aux_seq)
                all_targets.append(target_seq)
                all_station_ids.append(station_ids)
                all_dates.append(date_seq)
                all_static_features.append(static_features)
                
            except Exception as e:
                print(f"Error processing basin {basin}: {e}")
                continue
        
        # Combine data from all basins
        if len(all_mass_input) == 0:
            print("⚠️  No valid data found!")
            return {
                'mass_input': torch.empty(0, self.seq_length, 1).float(),
                'aux_input': torch.empty(0, self.seq_length, 3).float(),
                'target': torch.empty(0, self.pred_length).float(),
                'station_ids': torch.empty(0).long(),
                'dates': torch.empty(0, self.seq_length, 1).float(),
                'static_features': torch.empty(0, 2).float()
            }
        
        mass_input_all = np.concatenate(all_mass_input, axis=0)
        aux_input_all = np.concatenate(all_aux_input, axis=0)
        target_all = np.concatenate(all_targets, axis=0)
        station_ids_all = np.concatenate(all_station_ids, axis=0)
        dates_all = np.concatenate(all_dates, axis=0)
        static_features_all = np.concatenate(all_static_features, axis=0)
        
        print(f"✅ Data loaded:")
        print(f"  Mass input range: [{mass_input_all.min():.2f}, {mass_input_all.max():.2f}] mm (not normalized)")
        print(f"  Target range: [{target_all.min():.2f}, {target_all.max():.2f}] mm (not normalized)")
        print(f"  Aux input range: [{aux_input_all.min():.2f}, {aux_input_all.max():.2f}] (normalized)")
        
        return {
            'mass_input': torch.from_numpy(mass_input_all).float(),
            'aux_input': torch.from_numpy(aux_input_all).float(),
            'target': torch.from_numpy(target_all).float(),
            'station_ids': torch.from_numpy(station_ids_all).long(),
            'dates': torch.from_numpy(dates_all).float(),
            'static_features': torch.from_numpy(static_features_all).float()
        }
    
    def _compute_normalization_stats(self):
        """Compute normalization statistics from training data only"""
        
        temp_values = []
        static_values = []
        
        for basin in self.basins:
            file_path = os.path.join(f'{self.path}/snotel_raw/{basin}.zarr')
            
            try:
                df = load_forcing_mclstm(file_path)
                
                if len(df) == 0:
                    continue
                
                # Get training portion only
                train_len = int(len(df) * self.train_ratio)
                train_df = df.iloc[:train_len]
                
                if len(train_df) == 0:
                    continue
                
                # Collect temperature data
                temp_data = np.array([
                    train_df.TMAX.values,
                    train_df.TMIN.values, 
                    train_df.TAVG.values
                ]).T
                temp_values.append(temp_data)
                
                # Collect static data
                if basin in self.metadata:
                    static_data = np.array([
                        self.metadata[basin]['latitude'],
                        self.metadata[basin]['elevation']
                    ])
                    static_values.append(static_data)
                
            except Exception as e:
                print(f"Error computing stats for {basin}: {e}")
                continue
        
        if len(temp_values) == 0:
            print("⚠️  No data for normalization statistics!")
            self.temp_means = np.array([0., 0., 0.])
            self.temp_stds = np.array([1., 1., 1.])
            self.static_means = np.array([0., 0.])
            self.static_stds = np.array([1., 1.])
            return
        
        # Compute temperature statistics
        temp_all = np.concatenate(temp_values, axis=0)
        self.temp_means = np.mean(temp_all, axis=0)
        self.temp_stds = np.std(temp_all, axis=0)
        self.temp_stds = np.where(self.temp_stds == 0, 1, self.temp_stds)
        
        # Compute static statistics
        if len(static_values) > 0:
            static_all = np.vstack(static_values)
            self.static_means = np.mean(static_all, axis=0)
            self.static_stds = np.std(static_all, axis=0)
            self.static_stds = np.where(self.static_stds == 0, 1, self.static_stds)
        else:
            self.static_means = np.array([0., 0.])
            self.static_stds = np.array([1., 1.])
        
        print(f"✅ Normalization stats computed:")
        print(f"  Temperature means: {self.temp_means}")
        print(f"  Temperature stds: {self.temp_stds}")
        print(f"  Static means: {self.static_means}")
        print(f"  Static stds: {self.static_stds}")
    
    def get_normalization_stats(self):
        """Get normalization statistics for use in other datasets"""
        return {
            'temp_means': self.temp_means,
            'temp_stds': self.temp_stds,
            'static_means': self.static_means,
            'static_stds': self.static_stds
        }

def create_mclstm_datasets(basins, data_path, STATION_METADATA, seq_length=365, 
                          pred_length=15, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Create train/val/test datasets for MC-LSTM with proper normalization
    
    Returns:
        train_dataset, val_dataset, test_dataset
    """
    
    print("="*80)
    print("CREATING MC-LSTM DATASETS WITH PROPER NORMALIZATION")
    print("="*80)
    print(f"Mass input (PRCPSA): NOT normalized (keeps mass conservation)")
    print(f"Target (WTEQ): NOT normalized") 
    print(f"Auxiliary inputs (temperatures): Normalized")
    print(f"Static features (lat, elev): Normalized")
    print("="*80)
    
    # Create training dataset first (to compute normalization stats)
    print("Creating training dataset...")
    train_dataset = MCLSTMSnotelDataset(
        basins=basins,
        path=data_path,
        seq_length=seq_length,
        period='train',
        stride=5,
        pred_length=pred_length,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        metadata=STATION_METADATA,
        normalization_stats=None  # Will compute from training data
    )
    
    # Get normalization stats from training data
    norm_stats = train_dataset.get_normalization_stats()
    
    # Create validation dataset (using training normalization stats)
    print("Creating validation dataset...")
    val_dataset = MCLSTMSnotelDataset(
        basins=basins,
        path=data_path,
        seq_length=seq_length,
        period='val',
        stride=5,
        pred_length=pred_length,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        metadata=STATION_METADATA,
        normalization_stats=norm_stats  # Use training stats
    )
    
    # Create test dataset (using training normalization stats)
    print("Creating test dataset...")
    test_dataset = MCLSTMSnotelDataset(
        basins=basins,
        path=data_path,
        seq_length=seq_length,
        period='test',
        stride=5,
        pred_length=pred_length,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        metadata=STATION_METADATA,
        normalization_stats=norm_stats  # Use training stats
    )
    
    print(f"\n✅ DATASETS CREATED:")
    print(f"  Training:   {len(train_dataset):,} samples")
    print(f"  Validation: {len(val_dataset):,} samples")
    print(f"  Test:       {len(test_dataset):,} samples")
    
    return train_dataset, val_dataset, test_dataset

def test_mclstm_dataset():
    """Test the MC-LSTM dataset creation"""
    
    # Example station metadata
    STATION_METADATA = {
        'test_station': {'latitude': 40.0, 'elevation': 2500.0}
    }
    
    basins = ['test_station']  # Replace with your actual basins
    
    try:
        train_ds, val_ds, test_ds = create_mclstm_datasets(
            basins=basins,
            data_path='../data',
            STATION_METADATA=STATION_METADATA,
            seq_length=365,
            pred_length=15
        )
        
        # Test a sample
        if len(train_ds) > 0:
            sample = train_ds[0]
            mass_input, aux_input, target, station_id, dates, static_features = sample
            
            print(f"\n📊 SAMPLE DATA:")
            print(f"  Mass input shape: {mass_input.shape} (PRCPSA, not normalized)")
            print(f"  Mass input range: [{mass_input.min():.2f}, {mass_input.max():.2f}] mm")
            print(f"  Aux input shape: {aux_input.shape} (temperatures, normalized)")
            print(f"  Target shape: {target.shape} (WTEQ, not normalized)")
            print(f"  Target range: [{target.min():.2f}, {target.max():.2f}] mm")
            print(f"  Static features shape: {static_features.shape}")
            
            print(f"\n✅ MC-LSTM dataset test successful!")
        else:
            print(f"⚠️  No samples in training dataset")
            
    except Exception as e:
        print(f"❌ Dataset test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_mclstm_dataset()