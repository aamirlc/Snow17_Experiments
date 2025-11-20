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

# Make sure this points to your corrected dataset file
from temporal_dataset import TemporalSnotelDataset

# ==============================================================================
#  MODEL CLASS (Matches your script)
# ==============================================================================

class RegionalLSTM(nn.Module):
    """Regional LSTM model for direct WTEQ prediction."""
    
    def __init__(self, input_size=4, hidden_size=64, num_layers=1, 
                 output_size=15, dropout=0.0, static_size=2):
        super(RegionalLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size + static_size, hidden_size),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size),
            nn.ReLU()
        )
        
    def forward(self, x, static_features):
        lstm_out, (h_n, c_n) = self.lstm(x)
        final_output = lstm_out[:, -1, :]
        combined = torch.cat([final_output, static_features], dim=1)
        predictions = self.fc(combined)
        return predictions

# ==============================================================================
#  HELPER FUNCTIONS FOR METRICS (Added Here)
# ==============================================================================

def calculate_nse(obs, pred):
    """Calculate Nash-Sutcliffe Efficiency."""
    numerator = np.sum((obs - pred) ** 2)
    denominator = np.sum((obs - np.mean(obs)) ** 2)
    if denominator == 0:
        return -np.inf
    return 1 - (numerator / denominator)

def calculate_kge(obs, pred):
    """Calculate Kling-Gupta Efficiency."""
    if len(obs) < 2 or np.all(obs == obs[0]): return -np.inf
    r = np.corrcoef(obs, pred)[0, 1]
    if np.isnan(r): r = -1
    alpha = np.std(pred) / (np.std(obs) + 1e-9)
    beta = np.mean(pred) / (np.mean(obs) + 1e-9)
    return 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)

def calculate_rmse(obs, pred):
    """Calculate Root Mean Square Error."""
    return np.sqrt(np.mean((obs - pred) ** 2))

def calculate_bias(obs, pred):
    """Calculate Bias."""
    return np.mean(pred - obs)

# ==============================================================================
#  MAIN TRAINING FUNCTION (Modified)
# ==============================================================================

def train_regional_lstm(basins, data_path, num_epochs, batch_size, learning_rate, seed, patience, save_path, metadata):
    """
    Training function for regional LSTM model.
    """
    # Set seeds for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(save_path, exist_ok=True)
    
    # Load datasets
    print("Loading datasets...")
    train_dataset = TemporalSnotelDataset(
        basins=basins, path=data_path, period='train', train_ratio=0.7,
        val_ratio=0.15, test_ratio=0.15, seq_length=365, pred_length=15, stride=2, metadata=metadata
    )    
    val_dataset = TemporalSnotelDataset(
        basins=basins, path=data_path, period='val', seq_length=365, train_ratio=0.7,
        val_ratio=0.15, test_ratio=0.15, pred_length=15, stride=2,
        means=train_dataset.get_means(), stds=train_dataset.get_stds(), metadata=metadata
    )
    test_dataset = TemporalSnotelDataset(
        basins=basins, path=data_path, period='test', seq_length=365, pred_length=15, train_ratio=0.7,
        val_ratio=0.15, test_ratio=0.15, stride=2,
        means=train_dataset.get_means(), stds=train_dataset.get_stds(), metadata=metadata
    )
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Initialize model
    model = RegionalLSTM().to(device)
    
    # Training setup
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.MSELoss()
    
    # Training history & Early Stopping
    train_losses, val_losses, best_val_loss, epochs_no_improve = [], [], float('inf'), 0

    print("Starting training...")
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            x, y, _, _, _, _, static_features = batch
            x, y, static_features = x.to(device), y.to(device), static_features.to(device)
            optimizer.zero_grad()
            predictions = model(x, static_features)
            loss = criterion(predictions, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_losses.append(train_loss / len(train_loader))
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                x, y, _, _, _, _, static_features = batch
                x, y, static_features = x.to(device), y.to(device), static_features.to(device)
                predictions = model(x, static_features)
                loss = criterion(predictions, y)
                val_loss += loss.item()
        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        
        print(f"Epoch {epoch+1}: Train Loss: {train_losses[-1]:.4f}, Val Loss: {avg_val_loss:.4f}")

        # Early Stopping Logic
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({'model_state_dict': model.state_dict()}, os.path.join(save_path, 'best_regional_lstm.pth'))
            epochs_no_improve = 0
            print("Validation loss improved, saving model.")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered after {epoch + 1} epochs.")
                break 
    
    # ===== MODIFIED PART: FINAL EVALUATION WITH METRICS =====
    print("\nEvaluating on test set with the best model...")
    checkpoint = torch.load(os.path.join(save_path, 'best_regional_lstm.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    all_predictions_norm, all_targets_norm, all_station_ids = [], [], []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Final Evaluation"):
            x, y, station_ids, _, _, _, static_features = batch
            x, y, static_features = x.to(device), y.to(device), static_features.to(device)
            predictions = model(x, static_features)
            all_predictions_norm.append(predictions.cpu().numpy())
            all_targets_norm.append(y.cpu().numpy())
            all_station_ids.append(station_ids.cpu().numpy())
    
    # Concatenate all results
    all_predictions_norm = np.concatenate(all_predictions_norm)
    all_targets_norm = np.concatenate(all_targets_norm)
    all_station_ids = np.concatenate(all_station_ids)
    
    # Un-normalize
    means = train_dataset.get_means()
    stds = train_dataset.get_stds()
    wteq_mean = means['WTEQ']
    wteq_std = stds['WTEQ']
    all_preds = (all_predictions_norm * wteq_std) + wteq_mean
    all_targets = (all_targets_norm * wteq_std) + wteq_mean

    # --- Calculate and Print Overall Metrics ---
    preds_flat = all_preds.flatten()
    targets_flat = all_targets.flatten()
    print("\n--- Overall Test Set Metrics ---")
    print(f"NSE:  {calculate_nse(targets_flat, preds_flat):.4f}")
    print(f"KGE:  {calculate_kge(targets_flat, preds_flat):.4f}")
    print(f"RMSE: {calculate_rmse(targets_flat, preds_flat):.4f} mm")
    print(f"Bias: {calculate_bias(targets_flat, preds_flat):.4f} mm")
    print("--------------------------------\n")

    # --- Calculate and Save Site-wise Metrics ---
    print("Calculating and saving site-wise metrics...")
    results = []
    id_to_basin = {i: basin for i, basin in enumerate(basins)}
    for station_id in tqdm(np.unique(all_station_ids), desc="Evaluating Sites"):
        basin_name = id_to_basin.get(station_id)
        if basin_name is None: continue
        
        indices = np.where(all_station_ids == station_id)[0]
        site_preds = all_preds[indices].flatten()
        site_targets = all_targets[indices].flatten()

        if len(site_targets) > 1:
            results.append({
                'basin': basin_name,
                'nse': calculate_nse(site_targets, site_preds),
                'kge': calculate_kge(site_targets, site_preds),
                'rmse': calculate_rmse(site_targets, site_preds),
                'bias': calculate_bias(site_targets, site_preds)
            })

    results_df = pd.DataFrame(results)
    save_filename = os.path.join(save_path, 'baseline_metrics_site_by_site.csv')
    results_df.to_csv(save_filename, index=False)
    print(f"Site-by-site metrics saved to {save_filename}")
    print("\nSite-wise Metrics Summary:")
    print(results_df.describe())

    # Save losses and plot
    loss_history = pd.DataFrame({'epoch': range(1, len(train_losses) + 1), 'train_loss': train_losses, 'val_loss': val_losses})
    loss_history.to_csv(os.path.join(save_path, 'training_losses.csv'), index=False)
    
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch'); plt.ylabel('MSE Loss'); plt.title('Regional LSTM Training History')
    plt.legend(); plt.grid(True)
    plt.savefig(os.path.join(save_path, 'training_curves.png'))
    plt.show()

if __name__ == "__main__":
    stations = pd.read_csv('./csv_spare/snotel_locations.csv')
    STATION_METADATA = {
        row['paths']: {'elevation': row['elevation'], 'latitude': row['latitude']}
        for _, row in stations.iterrows()
    }

    selected_sites = pd.read_csv('./csv_spare/metrics_snow17.csv')
    all_sites = selected_sites['site'].tolist()

    all_sites = [s for s in all_sites if os.path.exists(f'../data/snotel_raw/{s}.zarr') and 'AK' not in s]

    # --- MODIFIED BLOCK ---
    print("Filtering valid basins (checking length and TAVG outliers)...")
    valid_basins = []
    for basin in all_sites:
        try:
            data = xr.open_zarr(f'../data/snotel_raw/{basin}.zarr').to_dataframe().dropna()
            
            # Check 1: Sufficient data
            if len(data) < 365 * 7:
                # print(f"Skipping {basin}: Insufficient data.")
                continue

            # Check 2: Temperature Outlier Check
            if 'TAVG' in data.columns:
                if data['TAVG'].min() < -100 or data['TAVG'].max() > 100:
                    print(f"Skipping {basin}: Outlier TAVG detected (min: {data['TAVG'].min()}, max: {data['TAVG'].max()})")
                    continue
            else:
                # print(f"Skipping {basin}: TAVG column not found.")
                continue

            # If all checks pass
            valid_basins.append(basin)
            
        except Exception as e:
            # print(f"Skipping {basin}: Error loading data. {e}")
            continue
    # --- END MODIFIED BLOCK ---

    print(f"Using {len(valid_basins)} valid basins")
    # valid_basins = valid_basins[3:]
    run_numbers = [i for i in range(1, 11)]
    seeds = [42 + (run_number - 1) * 100 for run_number in run_numbers]
    #valid_basins = valid_basins[3:]
    
    for _ in seeds:
        np.random.seed(442)
        np.random.shuffle(valid_basins)

        torch.multiprocessing.set_sharing_strategy('file_system')

        train_regional_lstm(
            basins=valid_basins,
            data_path='../data',
            num_epochs=15,
            batch_size=256,
            learning_rate=0.001,
            seed=_,
            patience=5,
            save_path=f'../results/baseline_lstm_{((_ - 42) / 100) + 1}',
            metadata=STATION_METADATA
        )

        print(f"Training complete!")