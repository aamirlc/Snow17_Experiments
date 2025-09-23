#!/usr/bin/env python3
"""
NeuralHydrology MC-LSTM Implementation for SNOTEL
Based on the exact implementation from NeuralHydrology framework

Key differences from original Hoedt:
1. Uses "trash cell" (index 0) that's excluded from predictions
2. All inputs (mass + aux) used for gate computations
3. L1 normalization: c / (c.norm(1) + 1e-5)
4. Different gate normalizations: sigmoid for input, ReLU for redistribution
5. Prediction = sum of outgoing mass (excluding trash cell)

Usage: python neuralhydrology_mclstm.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import os
import time
import json
from datetime import datetime
import xarray as xr
import warnings
warnings.filterwarnings('ignore')

# Import the proper MC-LSTM dataset
from mc_lstm_dataset import create_mclstm_datasets

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class NormalizedGate(nn.Module):
    """Gate with normalized activation function (from NeuralHydrology)"""
    
    def __init__(self, in_features: int, out_shape: tuple, normalizer: str):
        super().__init__()
        self.fc = nn.Linear(in_features=in_features, out_features=out_shape[0] * out_shape[1])
        self.out_shape = out_shape
        
        if normalizer == "normalized_sigmoid":
            self.activation = nn.Sigmoid()
        elif normalizer == "normalized_relu":
            self.activation = nn.ReLU()
        else:
            raise ValueError(f"Unknown normalizer {normalizer}")
            
        self._reset_parameters()
    
    def _reset_parameters(self):
        nn.init.orthogonal_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with L1 normalization"""
        h = self.fc(x).view(-1, *self.out_shape)
        return F.normalize(self.activation(h), p=1, dim=-1)

class StandardGate(nn.Module):
    """Standard sigmoid gate (from NeuralHydrology)"""
    
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc = nn.Linear(in_features=in_features, out_features=out_features)
        self._reset_parameters()
    
    def _reset_parameters(self):
        nn.init.orthogonal_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc(x))

class NeuralHydrologyMCLSTMCell(nn.Module):
    """
    Exact NeuralHydrology MC-LSTM Cell implementation
    """
    
    def __init__(self, mass_input_size: int, aux_input_size: int, hidden_size: int, 
                 initial_forget_bias: float = None):
        super().__init__()
        
        self.mass_input_size = mass_input_size
        self.aux_input_size = aux_input_size
        self.hidden_size = hidden_size
        
        # Gate input size: mass + aux + normalized cell states
        gate_inputs = aux_input_size + hidden_size + mass_input_size
        
        # Initialize gates (exact NeuralHydrology implementation)
        self.output_gate = StandardGate(in_features=gate_inputs, out_features=hidden_size)
        
        self.input_gate = NormalizedGate(
            in_features=gate_inputs,
            out_shape=(mass_input_size, hidden_size),
            normalizer="normalized_sigmoid"
        )
        
        self.redistribution = NormalizedGate(
            in_features=gate_inputs,
            out_shape=(hidden_size, hidden_size),
            normalizer="normalized_relu"
        )
        
        # Apply initial forget bias if specified
        if initial_forget_bias is not None:
            nn.init.constant_(self.output_gate.fc.bias, val=initial_forget_bias)
    
    def forward(self, x_m: torch.Tensor, x_a: torch.Tensor) -> tuple:
        """
        Forward pass through MC-LSTM cell
        
        Args:
            x_m: Mass input [seq_len, batch, mass_features] - precipitation
            x_a: Auxiliary input [seq_len, batch, aux_features] - temps + statics
            
        Returns:
            m_out: Outgoing mass [seq_len, batch, hidden_size]
            c: Cell states [seq_len, batch, hidden_size]
        """
        seq_len, batch_size, _ = x_m.size()
        
        # Initialize cell states (including trash cell at index 0)
        ct = x_m.new_zeros((batch_size, self.hidden_size))
        
        m_out, c = [], []
        
        for xt_m, xt_a in zip(x_m, x_a):
            mt_out, ct = self._step(xt_m, xt_a, ct)
            m_out.append(mt_out)
            c.append(ct)
        
        m_out = torch.stack(m_out)  # [seq_len, batch, hidden_size]
        c = torch.stack(c)          # [seq_len, batch, hidden_size]
        
        return m_out, c
    
    def _step(self, xt_m, xt_a, c):
        """Single timestep of MC-LSTM (exact NeuralHydrology logic)"""
        
        # L1 normalization of cell states (NeuralHydrology version)
        c_normalized = c / (c.norm(1, dim=-1, keepdim=True) + 1e-5)
        
        # Concatenate all inputs for gate computation
        features = torch.cat([xt_m, xt_a, c_normalized], dim=-1)
        
        # Compute gate activations
        i = self.input_gate(features)    # [batch, mass_input_size, hidden_size]
        r = self.redistribution(features)  # [batch, hidden_size, hidden_size] 
        o = self.output_gate(features)   # [batch, hidden_size]
        
        # Distribute incoming mass over cell states
        m_in = torch.matmul(xt_m.unsqueeze(-2), i).squeeze(-2)  # [batch, hidden_size]
        
        # Redistribute mass in cell states using redistribution matrix
        m_sys = torch.matmul(c.unsqueeze(-2), r).squeeze(-2)    # [batch, hidden_size]
        
        # Compute new mass states
        m_new = m_in + m_sys
        
        # Return outgoing mass and update cell states
        m_out = o * m_new           # Outgoing mass
        c_new = (1 - o) * m_new     # Remaining mass in cells
        
        return m_out, c_new

class NeuralHydrologySNOTELModel(nn.Module):
    """
    SNOTEL model using NeuralHydrology MC-LSTM implementation
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config['hidden_size']
        
        if self.hidden_size <= 1:
            raise ValueError("At least hidden size 2 required for trash cell + mass cells")
        
        # MC-LSTM cell with trash cell
        self.mclstm = NeuralHydrologyMCLSTMCell(
            mass_input_size=1,      # PRCPSA only
            aux_input_size=5,       # TMAX, TMIN, TAVG + lat, elev
            hidden_size=self.hidden_size,
            initial_forget_bias=config.get('initial_forget_bias', None)
        )
        
        # No additional output layer needed - prediction is sum of outgoing mass
        self.dropout = nn.Dropout(config.get('dropout', 0.1))
        
    def forward(self, batch):
        """Forward pass following NeuralHydrology logic"""
        mass_input, aux_input, target, station_ids, dates, static_features = batch
        
        batch_size, seq_len, _ = mass_input.shape
        
        # Prepare mass input (precipitation) - transpose for MC-LSTM: [seq_len, batch, 1]
        x_m = mass_input.transpose(0, 1)  # PRCPSA (not normalized, in mm)
        
        # Prepare auxiliary input - combine temps + static, transpose: [seq_len, batch, 5]
        # Repeat static features across sequence
        static_repeated = static_features.unsqueeze(1).repeat(1, seq_len, 1)  # [batch, seq_len, 2]
        x_a = torch.cat([aux_input, static_repeated], dim=-1).transpose(0, 1)  # [seq_len, batch, 5]
        
        # Forward pass through MC-LSTM
        m_out, c = self.mclstm(x_m, x_a)  # Both [seq_len, batch, hidden_size]
        
        # NeuralHydrology prediction: sum of outgoing mass excluding trash cell (index 0)
        # Use only the final timestep for prediction
        final_m_out = m_out[-1, :, :]  # [batch, hidden_size]
        
        # Exclude trash cell (index 0) and sum remaining cells
        prediction = final_m_out[:, 1:].sum(dim=-1, keepdim=True)  # [batch, 1]
        
        # Repeat prediction for all forecast horizons (15 days)
        predictions = prediction.repeat(1, self.config['pred_length'])  # [batch, 15]
        
        return predictions
    
    def get_intermediate_states(self, batch):
        """Get intermediate states for analysis"""
        mass_input, aux_input, target, station_ids, dates, static_features = batch
        batch_size, seq_len, _ = mass_input.shape
        
        # Prepare inputs
        x_m = mass_input.transpose(0, 1)
        static_repeated = static_features.unsqueeze(1).repeat(1, seq_len, 1)
        x_a = torch.cat([aux_input, static_repeated], dim=-1).transpose(0, 1)
        
        # Get states
        m_out, c = self.mclstm(x_m, x_a)
        
        return {
            'outgoing_mass': m_out.transpose(0, 1),  # [batch, seq_len, hidden_size]
            'cell_states': c.transpose(0, 1),        # [batch, seq_len, hidden_size]
            'trash_cell': c.transpose(0, 1)[:, :, 0], # [batch, seq_len] - trash cell only
            'active_cells': c.transpose(0, 1)[:, :, 1:] # [batch, seq_len, hidden_size-1]
        }

class NeuralHydrologyValidator:
    """
    Validator for NeuralHydrology MC-LSTM mass conservation
    """
    
    def __init__(self, tolerance=1e-6):
        self.tolerance = tolerance
        
    def verify_mass_conservation(self, model, batch):
        """
        Verify mass conservation using NeuralHydrology approach
        """
        mass_input, aux_input, target, station_ids, dates, static_features = batch
        batch_size, seq_len, _ = mass_input.shape
        
        # Get intermediate states
        states = model.get_intermediate_states(batch)
        m_out = states['outgoing_mass']  # [batch, seq_len, hidden_size]
        c = states['cell_states']        # [batch, seq_len, hidden_size]
        
        max_violation = 0.0
        
        # Mass conservation check: mass_in = mass_stored + mass_out
        with torch.no_grad():
            for t in range(seq_len):
                # Mass input at timestep t
                mass_in = mass_input[:, t, 0]  # PRCPSA [batch]
                
                # Mass stored in cells at timestep t
                mass_stored = c[:, t, :].sum(dim=1)  # [batch]
                
                # Mass output at timestep t  
                mass_out_t = m_out[:, t, :].sum(dim=1)  # [batch]
                
                if t == 0:
                    # At t=0, all input should be stored (no previous mass)
                    expected_stored = mass_in
                else:
                    # At t>0, current stored = previous stored + input - output
                    prev_stored = c[:, t-1, :].sum(dim=1)
                    expected_stored = prev_stored + mass_in - m_out[:, t-1, :].sum(dim=1)
                
                # Check conservation violation
                violation = torch.abs(mass_stored - expected_stored).max().item()
                max_violation = max(max_violation, violation)
        
        return max_violation

def train_neuralhydrology_mclstm(basins, data_path, STATION_METADATA, num_epochs=50,
                                batch_size=32, learning_rate=0.001, hidden_size=64):
    """
    Train NeuralHydrology MC-LSTM implementation
    """
    print("="*80)
    print("TRAINING NEURALHYDROLOGY MC-LSTM FOR SNOTEL")
    print("="*80)
    print(f"Implementation: Exact NeuralHydrology framework version")
    print(f"Key features: Trash cell, L1 norm, normalized gates")
    print(f"Device: {DEVICE}")
    print(f"Basins: {len(basins)}")
    print(f"Hidden size: {hidden_size} (includes 1 trash cell)")
    print("="*80)
    
    # Configuration
    config = {
        'hidden_size': hidden_size,
        'pred_length': 15,
        'learning_rate': learning_rate,
        'dropout': 0.1,
        'initial_forget_bias': -1.0,  # Start with closed output gate
        'device': DEVICE
    }
    
    # Create datasets using proper MC-LSTM dataset
    print("Creating MC-LSTM datasets with proper normalization...")
    
    train_dataset, val_dataset, test_dataset = create_mclstm_datasets(
        basins=basins,
        data_path=data_path,
        STATION_METADATA=STATION_METADATA,
        seq_length=365,
        pred_length=15,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15
    )
    
    print(f"✅ Training samples: {len(train_dataset):,}")
    print(f"✅ Validation samples: {len(val_dataset):,}")
    print(f"✅ Test samples: {len(test_dataset):,}")
    
    # Data loaders (compatible with MC-LSTM dataset format)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    # Initialize model
    model = NeuralHydrologySNOTELModel(config).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    # Mass conservation validator
    validator = NeuralHydrologyValidator(tolerance=1e-6)
    
    print(f"\nModel Architecture:")
    print(f"✅ Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"✅ Hidden cells: {hidden_size} (1 trash + {hidden_size-1} active)")
    print(f"✅ Initial forget bias: {config['initial_forget_bias']}")
    print(f"✅ Mass input: PRCPSA (not normalized, in mm)")
    print(f"✅ Target: WTEQ (not normalized, in mm)")
    print(f"✅ Auxiliary: Temperatures (normalized)")
    
    # Training metrics
    training_history = {'train_loss': [], 'val_loss': [], 'mass_violations': []}
    best_val_loss = float('inf')
    
    print(f"\nStarting Training...")
    print("-"*80)
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        epoch_start = time.time()
        
        # Training phase
        model.train()
        epoch_train_loss = 0
        train_violations = []
        
        for batch_idx, batch in enumerate(train_loader):
            # Batch format from MC-LSTM dataset:
            # mass_input, aux_input, target, station_ids, dates, static_features = batch
            
            # Move tensors to device
            batch_device = []
            for item in batch:
                if torch.is_tensor(item):
                    batch_device.append(item.to(DEVICE))
                else:
                    batch_device.append(item)
            
            optimizer.zero_grad()
            predictions = model(batch_device)
            targets = batch_device[2]  # target is at index 2
            
            loss = criterion(predictions, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_train_loss += loss.item()
            
            # Check mass conservation on sample batches
            if batch_idx % 100 == 0:
                violation = validator.verify_mass_conservation(model, batch_device)
                train_violations.append(violation)
        
        avg_train_loss = epoch_train_loss / len(train_loader)
        avg_train_violation = np.mean(train_violations) if train_violations else 0
        
        # Validation phase  
        model.eval()
        epoch_val_loss = 0
        val_violations = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                batch = [item.to(DEVICE) if torch.is_tensor(item) else item for item in batch]
                
                predictions = model(batch)
                targets = batch[2]
                loss = criterion(predictions, targets)
                epoch_val_loss += loss.item()
                
                if batch_idx % 50 == 0:
                    violation = validator.verify_mass_conservation(model, batch)
                    val_violations.append(violation)
        
        avg_val_loss = epoch_val_loss / len(val_loader)
        avg_val_violation = np.mean(val_violations) if val_violations else 0
        
        # Update learning rate
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(avg_val_loss)
        new_lr = optimizer.param_groups[0]['lr']
        
        # Record metrics
        training_history['train_loss'].append(avg_train_loss)
        training_history['val_loss'].append(avg_val_loss)
        training_history['mass_violations'].append(avg_val_violation)
        
        # Print progress
        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch+1:3d}/{num_epochs} | Time: {epoch_time:.1f}s | LR: {new_lr:.2e}")
        print(f"  Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")
        print(f"  Mass Violations: Train={avg_train_violation:.2e} | Val={avg_val_violation:.2e}")
        
        # Conservation quality check
        if avg_val_violation < 1e-8:
            print(f"  ✅ Excellent mass conservation!")
        elif avg_val_violation > 1e-4:
            print(f"  ⚠️  High violation rate!")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'model_state_dict': model.state_dict(),
                'config': config,
                'epoch': epoch,
                'loss': avg_val_loss,
                'training_history': training_history
            }, 'best_neuralhydrology_mclstm.pth')
            print(f"  ★ New best model saved! Val Loss: {avg_val_loss:.6f}")
        
        if new_lr != old_lr:
            print(f"  📉 LR reduced: {old_lr:.2e} → {new_lr:.2e}")
        
        print()
    
    total_time = time.time() - start_time
    print(f"Training completed in {total_time/3600:.2f} hours")
    print(f"Best validation loss: {best_val_loss:.6f}")
    
    return model, training_history

def main():
    """Main function to train NeuralHydrology MC-LSTM"""
    print("NEURALHYDROLOGY MC-LSTM FOR SNOTEL")
    print("="*50)
    print("Exact implementation from NeuralHydrology framework")
    print("Features: Trash cell, L1 normalization, normalized gates")
    print("="*50)
    
    # Load station metadata (your existing setup)
    try:
        stations = pd.read_csv('snotel_locations.csv')
        selected_sites = pd.read_csv('clusters.csv')
        
        STATION_METADATA = {}
        for _, row in stations.iterrows():
            STATION_METADATA[row['paths']] = {
                'elevation': row['elevation'],
                'latitude': row['latitude']
            }
        
        train_basins = selected_sites['site_id'].to_list()
        print(f"✅ Loaded metadata for {len(STATION_METADATA)} stations")
        
    except FileNotFoundError as e:
        print(f"❌ CSV file not found: {e}")
        exit(1)
    
    # Filter basins (your existing logic)
    try:
        basins_to_exclude = pd.read_csv('train_basins.csv')['basin'].to_list()
    except FileNotFoundError:
        basins_to_exclude = []
    
    train_basins = [basin for basin in train_basins if os.path.exists(f'../data/snotel_raw/{basin}.zarr')]
    train_basins = [basin for basin in train_basins if basin not in basins_to_exclude]
    train_basins = [basin for basin in train_basins if 'AK' not in basin]
    
    valid_basins = []
    for basin in train_basins:
        try:
            data_basin = xr.open_zarr(f'../data/snotel_raw/{basin}.zarr').to_dataframe()
            data_basin = data_basin.dropna()
            if data_basin['PRCPSA'].shape[0] > 365 * 7:
                valid_basins.append(basin)
        except Exception:
            pass
    
    valid_basins = valid_basins[:100]
    print(f"✅ Valid basins for training: {len(valid_basins)}")
    
    if len(valid_basins) == 0:
        print("❌ No valid basins found!")
        exit(1)
    
    # Train model
    try:
        model, history = train_neuralhydrology_mclstm(
            basins=valid_basins,
            data_path='../data',
            STATION_METADATA=STATION_METADATA,
            num_epochs=30,
            batch_size=32,
            learning_rate=0.001,
            hidden_size=64  # Includes 1 trash cell + 63 active cells
        )
        
        print("🎉 Training completed successfully!")
        print("Model saved as: best_neuralhydrology_mclstm.pth")
        
    except KeyboardInterrupt:
        print("\n⏹ Training interrupted")
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()