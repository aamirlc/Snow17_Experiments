from types import NoneType
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd
import os
from pathlib import Path
from temporal_dataset import TemporalSnotelDataset

class SiteLSTM(nn.Module):
    """LSTM model for individual site WTEQ prediction."""
    
    def __init__(self, input_size=4, hidden_size=64, num_layers=1, 
                 output_size=1, dropout=0.2):
        super(SiteLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size)
        )
        
    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_length, 4) - [PRCPSA, TMAX, TMIN, TAVG]
        Returns:
            predictions: (batch_size, 1) - single day WTEQ prediction
        """
        batch_size = x.size(0)
        
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        final_output = lstm_out[:, -1, :] 
        
        predictions = self.fc(final_output)
        
        return predictions

def train_single_site_model(site_name, data_path='../data', num_epochs=100, 
                           batch_size=32, learning_rate=0.001, 
                           early_stopping_patience=20, device=None,
                           hidden_size=64, save_models=True):
    """
    Train LSTM model for a single site.
    
    Args:
        site_name: Name of the site to train on
        data_path: Path to data directory
        num_epochs: Maximum number of epochs
        batch_size: Batch size for training
        learning_rate: Learning rate
        early_stopping_patience: Patience for early stopping
        device: Device to train on
        hidden_size: Hidden size for LSTM
        save_models: Whether to save the trained model
    
    Returns:
        dict: Training results and metrics
    """
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"\n{'='*60}")
    print(f"Training LSTM for site: {site_name}")
    print(f"Using device: {device}")
    print(f"{'='*60}")
    
    try:
        train_dataset = TemporalSnotelDataset(
            basins=[site_name],  
            path=data_path,
            period='train',
            seq_length=365,
            pred_length=1,
            stride=1
        )
        
        if len(train_dataset) == 0:
            print(f"No training data found for site {site_name}")
            return None
        
        val_dataset = TemporalSnotelDataset(
            basins=[site_name],
            path=data_path,
            period='val',
            seq_length=365,
            pred_length=1,
            stride=1,
            means=train_dataset.get_means(),
            stds=train_dataset.get_stds()
        )
        
        test_dataset = TemporalSnotelDataset(
            basins=[site_name],
            path=data_path,
            period='test',
            seq_length=365,
            pred_length=1,
            stride=1,
            means=train_dataset.get_means(),
            stds=train_dataset.get_stds()
        )
        
    except Exception as e:
        print(f"Error loading data for site {site_name}: {e}")
        return None
    
    # cearintg data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False) if len(val_dataset) > 0 else None
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False) if len(test_dataset) > 0 else None
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset) if val_dataset else 0}")
    print(f"Test samples: {len(test_dataset) if test_dataset else 0}")
    
    if len(train_dataset) < 10:  
        print(f"Insufficient training data for site {site_name} ({len(train_dataset)} samples)")
        return None
    
    model = SiteLSTM(
        input_size=4,
        hidden_size=hidden_size,
        num_layers=1,
        output_size=1,
        dropout=0.0
    ).to(device)
    
    # Training setup
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=False
    )
    criterion = nn.MSELoss()
    
    # Training history
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0
    
    print("Starting training...")
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        train_batches = 0
        
        for batch in train_loader:
            x, y, station_ids, dates, in_org, wteq, static_features = batch
            x = x.to(device)
            y = y.to(device)
            
            optimizer.zero_grad()
            predictions = model(x)
            loss = criterion(predictions, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            train_batches += 1
        
        avg_train_loss = train_loss / train_batches
        train_losses.append(avg_train_loss)
        
        if val_loader is not None:
            model.eval()
            val_loss = 0
            val_batches = 0
            
            with torch.no_grad():
                for batch in val_loader:
                    x, y, station_ids, dates, in_org, wteq, static_features = batch
                    x = x.to(device)
                    y = y.to(device)
                    
                    predictions = model(x)
                    loss = criterion(predictions, y)
                    
                    val_loss += loss.item()
                    val_batches += 1
            
            avg_val_loss = val_loss / val_batches if val_batches > 0 else avg_train_loss
        else:
            avg_val_loss = avg_train_loss  
        
        val_losses.append(avg_val_loss)
        
        scheduler.step(avg_val_loss)
        
        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            
            # Save best model
            if save_models:
                os.makedirs('site_models', exist_ok=True)
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': avg_train_loss,
                    'val_loss': avg_val_loss,
                    'means': train_dataset.get_means(),
                    'stds': train_dataset.get_stds(),
                    'site_name': site_name,
                    'hidden_size': hidden_size
                }, f'site_models/best_{site_name}.pth')
        else:
            patience_counter += 1
        
        # Early stopping check
        if patience_counter >= early_stopping_patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
        
        # Print progress every 10 epochs
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Patience: {patience_counter}/{early_stopping_patience}")
    
    # evaluating on the test set
    test_loss = None
    if test_loader is not None:
        print("Evaluating on test set...")
        
        # Load best model for testing
        if save_models and os.path.exists(f'site_models/best_{site_name}.pth'):
            checkpoint = torch.load(f'site_models/best_{site_name}.pth')
            model.load_state_dict(checkpoint['model_state_dict'])
        
        model.eval()
        test_loss = 0
        test_batches = 0
        
        with torch.no_grad():
            for batch in test_loader:
                x, y, station_ids, dates, in_org, wteq, static_features = batch
                x = x.to(device)
                y = y.to(device)
                
                predictions = model(x)
                loss = criterion(predictions, y)
                
                test_loss += loss.item()
                test_batches += 1
        
        test_loss = test_loss / test_batches if test_batches > 0 else None
    
    print(f"Training complete for {site_name}!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    if test_loss is not None:
        print(f"Test loss: {test_loss:.4f}")
    
    results = {
        'site_name': site_name,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_val_loss': best_val_loss,
        'test_loss': test_loss,
        'n_train_samples': len(train_dataset),
        'n_val_samples': len(val_dataset) if val_dataset else 0,
        'n_test_samples': len(test_dataset) if test_dataset else 0,
        'total_epochs': len(train_losses),
        'model': model,
        'means': train_dataset.get_means(),
        'stds': train_dataset.get_stds()
    }
    
    return results

def train_all_sites(basins, data_path='../data', num_epochs=100, 
                   batch_size=32, learning_rate=0.001, 
                   early_stopping_patience=20, hidden_size=64,
                   max_parallel_sites=None, save_models=True):
    """
    Train individual LSTM models for all sites.
    
    Args:
        basins: List of site names to train
        data_path: Path to data directory
        num_epochs: Maximum epochs per site
        batch_size: Batch size
        learning_rate: Learning rate
        early_stopping_patience: Early stopping patience
        hidden_size: LSTM hidden size
        max_parallel_sites: Maximum number of sites to train (None for all)
        save_models: Whether to save trained models
    
    Returns:
        dict: Results for all sites
    """
    
    device = torch.device("cuda:7" if torch.cuda.is_available() else "cpu")
    print(f"Training individual models for {len(basins)} sites")
    print(f"Using device: {device}")
    
    # Limit sites if requested
    if max_parallel_sites is not None:
        basins = basins[:max_parallel_sites]
        print(f"Limited to first {max_parallel_sites} sites")
    
    all_results = {}
    successful_sites = []
    failed_sites = []
    
    # Create results directory
    os.makedirs('site_models', exist_ok=True)
    
    # Train each site individually
    for i, site_name in enumerate(basins):
        print(f"\n[{i+1}/{len(basins)}] Training site: {site_name}")
        
        try:
            result = train_single_site_model(
                site_name=site_name,
                data_path=data_path,
                num_epochs=num_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                early_stopping_patience=early_stopping_patience,
                device=device,
                hidden_size=hidden_size,
                save_models=save_models
            )
            
            if result is not None:
                all_results[site_name] = result
                successful_sites.append(site_name)
                print(f"✓ Successfully trained {site_name}")
            else:
                failed_sites.append(site_name)
                print(f"✗ Failed to train {site_name} (insufficient data)")
                
        except Exception as e:
            failed_sites.append(site_name)
            print(f"✗ Error training {site_name}: {e}")
    
    # Create summary
    print(f"\n{'='*80}")
    print("TRAINING SUMMARY")
    print(f"{'='*80}")
    print(f"Successfully trained: {len(successful_sites)} sites")
    print(f"Failed: {len(failed_sites)} sites")
    
    if len(successful_sites) > 0:
        # Summary statistics
        avg_train_samples = np.mean([r['n_train_samples'] for r in all_results.values()])
        avg_epochs = np.mean([r['total_epochs'] for r in all_results.values()])
        avg_best_loss = np.mean([r['best_val_loss'] for r in all_results.values()])
        
        print(f"Average training samples per site: {avg_train_samples:.0f}")
        print(f"Average epochs to convergence: {avg_epochs:.0f}")
        print(f"Average best validation loss: {avg_best_loss:.4f}")
        
        # Save training summary
        summary_data = []
        for site_name, result in all_results.items():
            summary_data.append({
                'site': site_name,
                'n_train_samples': result['n_train_samples'],
                'n_val_samples': result['n_val_samples'],
                'n_test_samples': result['n_test_samples'],
                'total_epochs': result['total_epochs'],
                'best_val_loss': result['best_val_loss'],
                'test_loss': result['test_loss'] if result['test_loss'] is not None else np.nan
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv('site_training_summary.csv', index=False)
        print(f"Training summary saved to 'site_training_summary.csv'")
        
        # Create training visualization
        plot_training_summary(all_results)
    
    if len(failed_sites) > 0:
        print(f"\nFailed sites: {failed_sites[:10]}{'...' if len(failed_sites) > 10 else ''}")
    
    return {
        'results': all_results,
        'successful_sites': successful_sites,
        'failed_sites': failed_sites,
        'summary_df': summary_df if len(successful_sites) > 0 else None
    }

def plot_training_summary(all_results):
    """Create summary plots for all site training results."""
    
    if len(all_results) == 0:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Extract data
    sites = list(all_results.keys())
    train_samples = [all_results[site]['n_train_samples'] for site in sites]
    epochs = [all_results[site]['total_epochs'] for site in sites]
    val_losses = [all_results[site]['best_val_loss'] for site in sites]
    test_losses = [all_results[site]['test_loss'] for site in sites if all_results[site]['test_loss'] is not None]
    
    # Plot 1: Training samples distribution
    axes[0, 0].hist(train_samples, bins=20, alpha=0.7, edgecolor='black')
    axes[0, 0].set_xlabel('Number of Training Samples')
    axes[0, 0].set_ylabel('Number of Sites')
    axes[0, 0].set_title('Distribution of Training Samples per Site')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Epochs to convergence
    axes[0, 1].hist(epochs, bins=20, alpha=0.7, edgecolor='black')
    axes[0, 1].set_xlabel('Epochs to Convergence')
    axes[0, 1].set_ylabel('Number of Sites')
    axes[0, 1].set_title('Distribution of Training Epochs')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Validation loss distribution
    axes[1, 0].hist(val_losses, bins=20, alpha=0.7, edgecolor='black')
    axes[1, 0].set_xlabel('Best Validation Loss')
    axes[1, 0].set_ylabel('Number of Sites')
    axes[1, 0].set_title('Distribution of Best Validation Losses')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Training samples vs validation loss
    axes[1, 1].scatter(train_samples, val_losses, alpha=0.6)
    axes[1, 1].set_xlabel('Number of Training Samples')
    axes[1, 1].set_ylabel('Best Validation Loss')
    axes[1, 1].set_title('Training Samples vs Validation Loss')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('site_training_summary.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Training summary plot saved as 'site_training_summary.png'")

# Example usage
if __name__ == "__main__":
    # Define your sites
    basins = pd.read_csv('metrics_snow17.csv')['site'].tolist()  # Replace with your actual sites
    
    # Train individual models for all sites
    training_results = train_all_sites(
        basins=basins,
        data_path='../data',
        num_epochs=50,  # Reduce for testing
        batch_size=32,
        learning_rate=0.001,
        early_stopping_patience=15,
        hidden_size=64,
        max_parallel_sites=None,  # Test with first 10 sites
        save_models=True
    )
    
    print(f"\nTraining complete!")
    print(f"Successfully trained {len(training_results['successful_sites'])} models")
    
    # Access individual results
    if len(training_results['results']) > 0:
        first_site = list(training_results['results'].keys())[0]
        first_result = training_results['results'][first_site]
        print(f"Example - {first_site}: {first_result['total_epochs']} epochs, "
              f"validation loss: {first_result['best_val_loss']:.4f}")