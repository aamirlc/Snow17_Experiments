import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd
import os

from temporal_dataset import TemporalSnotelDataset

class ClusterRegionalLSTM(nn.Module):
    def __init__(self, input_size=4, hidden_size=128, num_layers=1, 
                 output_size=1, dropout=0.2, static_size=2):
        super(ClusterRegionalLSTM, self).__init__()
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
            nn.Linear(hidden_size + static_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size),
            nn.ReLU()
        )
        
    def forward(self, x, static_features):
        batch_size = x.size(0)
        lstm_out, (h_n, c_n) = self.lstm(x)
        final_output = lstm_out[:, -1, :]
        combined = torch.cat([final_output, static_features], dim=1)
        predictions = self.fc(combined)
        return predictions

def load_cluster_data(cluster_df_path):
    cluster_df = pd.read_csv(cluster_df_path)
    cluster_to_sites = {}
    site_to_cluster = {}
    for _, row in cluster_df.iterrows():
        site_id = row['site_id']
        cluster = row['cluster']
        if cluster not in cluster_to_sites:
            cluster_to_sites[cluster] = []
        cluster_to_sites[cluster].append(site_id)
        site_to_cluster[site_id] = cluster
    return cluster_to_sites, site_to_cluster

def train_cluster_regional_model(train_clusters, test_cluster, cluster_to_sites, 
                                data_path='../data', num_epochs=100, 
                                batch_size=32, learning_rate=0.001, 
                                early_stopping_patience=20, hidden_size=128,
                                save_models=True):
    device = torch.device("cuda:7" if torch.cuda.is_available() else "cpu")
    train_sites = []
    for cluster_id in train_clusters:
        if cluster_id in cluster_to_sites:
            train_sites.extend(cluster_to_sites[cluster_id])
    np.random.seed(42)
    val_size = max(1, int(len(train_sites) * 0.2)) if len(train_sites) > 0 else 0
    val_sites = np.random.choice(train_sites, size=val_size, replace=False).tolist() if val_size > 0 else []
    actual_train_sites = [site for site in train_sites if site not in val_sites]
    test_sites = cluster_to_sites.get(test_cluster, [])
    print(f"\n{'='*80}")
    print(f"Training Regional Model: Clusters {train_clusters} → Test Cluster {test_cluster}")
    print(f"{'='*80}")
    print(f"Training on {len(actual_train_sites)} sites from clusters {train_clusters}")
    print(f"Validation on {len(val_sites)} sites from training clusters")
    print(f"Testing on {len(test_sites)} sites from cluster {test_cluster}")
    print(f"Using device: {device}")
    if len(actual_train_sites) == 0:
        print("No training sites found!")
        return None
    try:
        train_dataset = TemporalSnotelDataset(
            basins=actual_train_sites,
            path=data_path,
            period='train',
            seq_length=365,
            pred_length=1,
            stride=1,
            train_ratio=1.0,
            val_ratio=0.0,
            test_ratio=0.0
        )
        if len(train_dataset) == 0:
            print("No training data found!")
            return None
        val_dataset = TemporalSnotelDataset(
            basins=val_sites,
            path=data_path,
            period='train',
            seq_length=365,
            pred_length=1,
            stride=1,
            train_ratio=1.0,
            val_ratio=0.0,
            test_ratio=0.0,
            means=train_dataset.get_means(),
            stds=train_dataset.get_stds()
        ) if len(val_sites) > 0 else None
        test_dataset = TemporalSnotelDataset(
            basins=test_sites,
            path=data_path,
            period='train',
            seq_length=365,
            pred_length=1,
            stride=1,
            train_ratio=1.0,
            val_ratio=0.0,
            test_ratio=0.0,
            means=train_dataset.get_means(),
            stds=train_dataset.get_stds()
        ) if len(test_sites) > 0 else None
    except Exception as e:
        print(f"Error loading data: {e}")
        return None
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False) if len(val_dataset) > 0 else None
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False) if test_dataset and len(test_dataset) > 0 else None
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset) if val_dataset else 0}")
    print(f"Test samples: {len(test_dataset) if test_dataset else 0}")
    model = ClusterRegionalLSTM(
        input_size=4,
        hidden_size=hidden_size,
        num_layers=1,
        output_size=1,
        dropout=0.2,
        static_size=2
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=False
    )
    criterion = nn.MSELoss()
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0
    print("Starting training...")
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        train_batches = 0
        for batch in train_loader:
            x, y, station_ids, dates, in_org, wteq, static_features = batch
            x = x.to(device)
            y = y.to(device)
            static_features = static_features.to(device)
            optimizer.zero_grad()
            predictions = model(x, static_features)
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
                    static_features = static_features.to(device)
                    predictions = model(x, static_features)
                    loss = criterion(predictions, y)
                    val_loss += loss.item()
                    val_batches += 1
            avg_val_loss = val_loss / val_batches if val_batches > 0 else avg_train_loss
        else:
            avg_val_loss = avg_train_loss
        val_losses.append(avg_val_loss)
        scheduler.step(avg_val_loss)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            if save_models:
                os.makedirs('cluster_models', exist_ok=True)
                model_name = f"cluster_regional_train{'-'.join(map(str, train_clusters))}_test{test_cluster}.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': avg_train_loss,
                    'val_loss': avg_val_loss,
                    'means': train_dataset.get_means(),
                    'stds': train_dataset.get_stds(),
                    'train_clusters': train_clusters,
                    'test_cluster': test_cluster,
                    'train_sites': train_sites,
                    'test_sites': test_sites,
                    'hidden_size': hidden_size
                }, f'cluster_models/{model_name}')
        else:
            patience_counter += 1
        if patience_counter >= early_stopping_patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Patience: {patience_counter}/{early_stopping_patience}")
    test_loss = None
    if test_loader is not None:
        print(f"Evaluating on held-out cluster {test_cluster}...")
        if save_models:
            model_name = f"cluster_regional_train{'-'.join(map(str, train_clusters))}_test{test_cluster}.pth"
            model_path = f'cluster_models/{model_name}'
            if os.path.exists(model_path):
                checkpoint = torch.load(model_path)
                model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        test_loss = 0
        test_batches = 0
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
        test_loss = test_loss / test_batches if test_batches > 0 else None
    print(f"Training complete!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    if test_loss is not None:
        print(f"Test loss on cluster {test_cluster}: {test_loss:.4f}")
    results = {
        'train_clusters': train_clusters,
        'test_cluster': test_cluster,
        'train_sites': train_sites,
        'test_sites': test_sites,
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

def train_all_cluster_combinations(cluster_df_path, data_path='../data', 
                                 num_epochs=100, batch_size=32, 
                                 learning_rate=0.001, early_stopping_patience=20,
                                 hidden_size=128, save_models=True):
    print("Loading cluster assignments...")
    cluster_to_sites, site_to_cluster = load_cluster_data(cluster_df_path)
    print(f"Found {len(cluster_to_sites)} clusters:")
    for cluster_id, sites in cluster_to_sites.items():
        print(f"  Cluster {cluster_id}: {len(sites)} sites")
    all_results = {}
    all_clusters = list(cluster_to_sites.keys())
    for test_cluster in all_clusters:
        train_clusters = [c for c in all_clusters if c != test_cluster]
        print(f"\n{'='*100}")
        print(f"TRAINING MODEL {test_cluster + 1}/4")
        print(f"{'='*100}")
        try:
            result = train_cluster_regional_model(
                train_clusters=train_clusters,
                test_cluster=test_cluster,
                cluster_to_sites=cluster_to_sites,
                data_path=data_path,
                num_epochs=num_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                early_stopping_patience=early_stopping_patience,
                hidden_size=hidden_size,
                save_models=save_models
            )
            if result is not None:
                all_results[f"test_cluster_{test_cluster}"] = result
                print(f"✓ Successfully trained model for test cluster {test_cluster}")
            else:
                print(f"✗ Failed to train model for test cluster {test_cluster}")
        except Exception as e:
            print(f"✗ Error training model for test cluster {test_cluster}: {e}")
    print(f"\n{'='*100}")
    print("TRAINING SUMMARY")
    print(f"{'='*100}")
    if len(all_results) > 0:
        summary_data = []
        for model_name, result in all_results.items():
            summary_data.append({
                'model': model_name,
                'train_clusters': str(result['train_clusters']),
                'test_cluster': result['test_cluster'],
                'n_train_sites': len(result['train_sites']),
                'n_test_sites': len(result['test_sites']),
                'n_train_samples': result['n_train_samples'],
                'n_test_samples': result['n_test_samples'],
                'total_epochs': result['total_epochs'],
                'best_val_loss': result['best_val_loss'],
                'test_loss': result['test_loss'] if result['test_loss'] is not None else np.nan
            })
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv('cluster_training_summary.csv', index=False)
        print(f"Successfully trained {len(all_results)}/4 models")
        print("\nModel Performance Summary:")
        print(f"{'Model':<20} {'Test Cluster':<12} {'Train Sites':<12} {'Test Sites':<11} {'Val Loss':<10} {'Test Loss':<10}")
        print("-" * 85)
        for _, row in summary_df.iterrows():
            print(f"{row['model']:<20} {row['test_cluster']:<12} {row['n_train_sites']:<12} "
                  f"{row['n_test_sites']:<11} {row['best_val_loss']:<10.4f} "
                  f"{row['test_loss']:<10.4f}" if not pd.isna(row['test_loss']) else f"{'N/A':<10}")
        plot_cluster_training_summary(all_results)
        print(f"\nFiles saved:")
        print(f"- cluster_training_summary.csv")
        print(f"- cluster_models/cluster_regional_train*.pth (model files)")
        print(f"- cluster_training_summary.png")
    else:
        print("No models were successfully trained!")
    return all_results

def plot_cluster_training_summary(all_results):
    if len(all_results) == 0:
        return
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    models = list(all_results.keys())
    test_clusters = [all_results[model]['test_cluster'] for model in models]
    val_losses = [all_results[model]['best_val_loss'] for model in models]
    test_losses = [all_results[model]['test_loss'] for model in models if all_results[model]['test_loss'] is not None]
    train_samples = [all_results[model]['n_train_samples'] for model in models]
    test_samples = [all_results[model]['n_test_samples'] for model in models]
    axes[0, 0].bar(test_clusters, val_losses, alpha=0.8, color='skyblue')
    axes[0, 0].set_xlabel('Test Cluster')
    axes[0, 0].set_ylabel('Best Validation Loss')
    axes[0, 0].set_title('Validation Loss by Test Cluster')
    axes[0, 0].grid(True, alpha=0.3)
    if len(test_losses) > 0:
        test_clusters_with_loss = [test_clusters[i] for i in range(len(test_clusters)) 
                                 if all_results[models[i]]['test_loss'] is not None]
        axes[0, 1].bar(test_clusters_with_loss, test_losses, alpha=0.8, color='lightcoral')
        axes[0, 1].set_xlabel('Test Cluster')
        axes[0, 1].set_ylabel('Test Loss')
        axes[0, 1].set_title('Test Loss by Test Cluster')
        axes[0, 1].grid(True, alpha=0.3)
    axes[1, 0].scatter(train_samples, val_losses, alpha=0.7, s=100, color='green')
    axes[1, 0].set_xlabel('Number of Training Samples')
    axes[1, 0].set_ylabel('Best Validation Loss')
    axes[1, 0].set_title('Training Samples vs Validation Loss')
    axes[1, 0].grid(True, alpha=0.3)
    for model_name, result in all_results.items():
        test_cluster = result['test_cluster']
        epochs = range(1, len(result['train_losses']) + 1)
        axes[1, 1].plot(epochs, result['train_losses'], 
                       label=f'Test Cluster {test_cluster} (Train)', linestyle='-', alpha=0.7)
        axes[1, 1].plot(epochs, result['val_losses'], 
                       label=f'Test Cluster {test_cluster} (Val)', linestyle='--', alpha=0.7)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].set_title('Training Curves for All Models')
    axes[1, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[1, 1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('cluster_training_summary.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Training summary plot saved as 'cluster_training_summary.png'")

if __name__ == "__main__":
    training_results = train_all_cluster_combinations(
        cluster_df_path='cluster_assignments.csv',
        data_path='../data',
        num_epochs=15,
        batch_size=256,
        learning_rate=0.001,
        early_stopping_patience=5,
        hidden_size=128,
        save_models=True
    )
    print(f"\nTraining complete!")
    print(f"Successfully trained {len(training_results)} out of 4 possible models")