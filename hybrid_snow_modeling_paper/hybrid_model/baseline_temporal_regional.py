import os 
import xarray as xr
import torch
import pandas as pd
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from temporal_dataset import TemporalSnotelDataset

class RegionalLSTM(nn.Module):
    """Regional LSTM model for direct WTEQ prediction."""
    
    def __init__(self, input_size=4, hidden_size=128, num_layers=1, 
                 output_size=1, dropout=0.0, static_size=2):
        super(RegionalLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM for temporal features
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Combine LSTM output with static features (lat, elevation)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size + static_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size)
        )
        
    def forward(self, x, static_features):
        """
        Args:
            x: (batch_size, seq_length, 4) - [PRCPSA, TMAX, TMIN, TAVG]
            static_features: (batch_size, 2) - [latitude, elevation]
        Returns:
            predictions: (batch_size, 15) - 15-day WTEQ predictions
        """
        batch_size = x.size(0)
        
        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Use final hidden state
        final_output = lstm_out[:, -1, :]  # (batch_size, hidden_size)
        
        # Combine with static features
        combined = torch.cat([final_output, static_features], dim=1)
        
        # Final prediction
        predictions = self.fc(combined)
        
        return predictions

def train_regional_lstm(basins, data_path='../data', num_epochs=150, 
                       batch_size=256, learning_rate=0.001):
    """
    Training function for regional LSTM model.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load datasets
    print("Loading datasets...")
    train_dataset = TemporalSnotelDataset(
        basins=basins, 
        path=data_path, 
        period='train',
        seq_length=365,
        pred_length=1,
        stride=1
    )
    
    val_dataset = TemporalSnotelDataset(
        basins=basins, 
        path=data_path, 
        period='val',
        seq_length=365,
        pred_length=1,
        stride=1,
        means=train_dataset.get_means(),
        stds=train_dataset.get_stds()
    )
    
    test_dataset = TemporalSnotelDataset(
        basins=basins, 
        path=data_path, 
        period='test',
        seq_length=365,
        pred_length=1,
        stride=1,
        means=train_dataset.get_means(),
        stds=train_dataset.get_stds()
    )
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Initialize model
    model = RegionalLSTM(
        input_size=4,      # PRCPSA, TMAX, TMIN, TAVG
        hidden_size=128,
        num_layers=1,
        output_size=1,    # 15-day predictions
        dropout=0.0,
        static_size=2      # latitude, elevation
    ).to(device)
    
    # Training setup
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )
    criterion = nn.MSELoss()
    
    # Training history
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    print("Starting training...")
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        train_batches = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            x, y, station_ids, dates, in_org, wteq, static_features = batch
            x = x.to(device)
            y = y.to(device)
            static_features = static_features.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            predictions = model(x, static_features)
            loss = criterion(predictions, y)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            train_batches += 1
        
        avg_train_loss = train_loss / train_batches
        train_losses.append(avg_train_loss)
        
        # Validation
        model.eval()
        val_loss = 0
        val_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                x, y, station_ids, dates, in_org, wteq, static_features = batch
                x = x.to(device)
                y = y.to(device)
                static_features = static_features.to(device)
                
                predictions = model(x, static_features)
                loss = criterion(predictions, y)
                
                val_loss += loss.item()
                val_batches += 1
        
        avg_val_loss = val_loss / val_batches
        val_losses.append(avg_val_loss)
        
        # Learning rate scheduling
        scheduler.step(avg_val_loss)
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
            }, 'best_regional_lstm.pth')
        
        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
    
    # Test evaluation
    print("\nEvaluating on test set...")
    model.eval()
    test_loss = 0
    test_batches = 0
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch in test_loader:
            x, y, station_ids, dates, in_org, wteq, static_features = batch
            x = x.to(device)
            y = y.to(device)
            static_features = static_features.to(device)
            
            predictions = model(x, static_features)
            loss = criterion(predictions, y)
            
            test_loss += loss.item()
            test_batches += 1
            
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(y.cpu().numpy())
    
    avg_test_loss = test_loss / test_batches
    print(f"Test Loss: {avg_test_loss:.4f}")
    
    # Plot training curves
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Regional LSTM Training History')
    plt.legend()
    plt.grid(True)
    plt.show()
    
    return model, train_losses, val_losses, avg_test_loss

# Example usage
if __name__ == "__main__":
    # Define your basins (station IDs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Param limits

    limits = {
        'scf': (0.7, 1.6),
        'uadj': (0.05, 0.2),
        'mfmax': (0.6, 2.5),
        'mfmin': (0.05, 0.59),
        'tipm': (0.1, 1.0),
        #'nmf': (0.05, 0.30),
        'plwhc': (0, 0.4),
        'pxtemp1': (-3, 0),
        'pxtemp2': (0, 3),
    }

    # Metadata

    stations = pd.read_csv('snotel_locations.csv')
    selected_sites = pd.read_csv('clusters.csv')


    STATION_METADATA = {} 
    for _, row in stations.iterrows():
        STATION_METADATA[row['paths']] = {
            'elevation': row['elevation'],
            'latitude': row['latitude']
        }

    train_basins = selected_sites['site_id'].to_list()

    basins_to_exclude = pd.read_csv('train_basins.csv')['basin'].to_list()

    # filter train basins to only include those existing in the folder with the data

    train_basins = [basin for basin in train_basins if os.path.exists(f'../data/snotel_raw/{basin}.zarr')]
    train_basins = [basin for basin in train_basins if basin not in basins_to_exclude]

    # count the number of basins with 'AK' in the name, and exclude ALASKA basins

    train_basins = [basin for basin in train_basins if 'AK' not in basin]


    valid_basins = []

    # site_trained = 'temporal_experiments/individual_half_trained/'
    # trained_sites = []
    # files_in_site_trained = os.listdir(site_trained)
    # for files in files_in_site_trained: 
    #     if files.endswith('best_model.pth'):
    #         trained_sites.append(files[5:-15])


    for basin in train_basins:
        data_basin = xr.open_zarr(f'../data/snotel_raw/{basin}.zarr').to_dataframe()
        data_basin = data_basin.dropna()
        if data_basin['PRCPSA'].shape[0] > 365 * 7:
            valid_basins.append(basin)
        elif basin == '618_CO_SNTL':
            print("Excluding basin 618_CO_SNTL due to insufficient data.")
        else:
            print(f"Excluding basin {basin} due to insufficient data.")

    train_basins = valid_basins
    print(len(train_basins), "valid basins for training")

        # Train the model
    model, train_losses, val_losses, test_loss = train_regional_lstm(
        basins=train_basins,
        data_path='../data',
        num_epochs=50,
        batch_size=32,
        learning_rate=0.001
    )
    
    print(f"Training complete! Final test loss: {test_loss:.4f}")