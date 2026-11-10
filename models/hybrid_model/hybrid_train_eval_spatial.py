import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import json

from src.snotel_dataset import SnotelDataset
from torch.optim import Adam
import torch.nn as nn
from torch.nn import functional as F

from torch.utils.data import DataLoader
from sklearn.model_selection import KFold, train_test_split

from utils import get_julian_day, compute_static_stats, normalize_statics
import pickle

from temporal_dataset import TemporalSnotelDataset
from datetime import datetime

from matplotlib import pyplot as plt


PARAM_NAMES = ('scf', 'uadj', 'mfmax', 'mfmin', 'tipm', 'plwhc', 'pxtemp1', 'pxtemp2')


def _hybrid_forward(model, x, oi, d, statics, snow_model, parameter_limits, device,
                    use_statics=True, static_stats=None):
    """
    Shared forward pass of the hybrid model for one batch.

    statics : (batch, 2) raw [latitude, elevation]. The raw per-sample values
    are passed to SNOW-17 (latitude -> melt factor seasonality, elevation ->
    atmospheric pressure). If ``use_statics`` the LSTM additionally receives the
    statics normalized with the training-set ``static_stats``.

    Returns (y_pred (batch, seq) float64 SWE in mm, raw LSTM outputs (batch, seq, 8)).
    """
    latitude = statics[:, 0].double()
    elevation = statics[:, 1].double()
    date = d[:, :, 0]
    jday = get_julian_day(date).to(device)

    if use_statics:
        if static_stats is None:
            raise ValueError("use_statics=True requires static_stats (training-set mean/std of lat/elev).")
        params = model(x, normalize_statics(statics, static_stats))
    else:
        params = model(x)

    # (8, batch, seq); constrain each parameter to its range with a sigmoid
    raw = params.permute(2, 0, 1)
    p = {}
    for name, value in zip(PARAM_NAMES, raw):
        lo, hi = parameter_limits[name]
        p[name] = torch.sigmoid(value.to(device)) * (hi - lo) + lo

    # nmf fixed at 0.15 and mbase at 0.0 (same as the standalone calibration)
    y_pred = snow_model(jday, oi[:, :, 0], oi[:, :, -1], latitude, elevation, 24,
                        p['scf'], p['uadj'], 0.0, p['mfmax'], p['mfmin'], p['tipm'], 0.15,
                        p['plwhc'], p['pxtemp1'], p['pxtemp2']).to(device)
    return y_pred, params


def train(model, 
          optimizer, 
          dataloader, 
          snow_model, 
          parameter_limits, 
          pred_length=15,
          device='cuda:0',
          use_statics=True,
          static_stats=None):

    """Training of an epoch."""

    model.train()
    loss_avg = 0.0

    pbar = tqdm(total=len(dataloader), desc="Training", unit="batch")

    for i, (x, y, stations, d, oi, oo, statics) in enumerate(dataloader):
            
        x, y = x.to(device), y.to(device).double()
        oi, oo = oi.to(device), oo.to(device).double()
        statics, stations = statics.to(device), stations.to(device)

        optimizer.zero_grad() 

        y_pred, _ = _hybrid_forward(model, x, oi, d, statics, snow_model, parameter_limits,
                                    device, use_statics=use_statics, static_stats=static_stats)

        loss = F.mse_loss(oo, y_pred[:, -pred_length:])

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        loss_avg += loss.item()

        pbar.update(1)
        pbar.set_postfix(loss=loss.item())

    return loss_avg / len(dataloader)

def evaluate(model, 
             optimizer, 
             dataloader, 
             snow_model, 
             parameter_limits,
             pred_length=15,
             device='cuda:0',
             use_statics=True,
             static_stats=None):
    
    """Validation of an epoch."""

    model.eval()
    loss_avg = 0.0

    obs, preds, dates, param = [], [], [], []

    pbar = tqdm(total=len(dataloader), desc="Evaluation", unit="batch")

    with torch.no_grad():
        for i, (x, y, stations, d, oi, oo, statics) in enumerate(dataloader):
            x, y = x.to(device), y.to(device).double()
            oi, oo = oi.to(device), oo.to(device).double()
            statics, stations = statics.to(device), stations.to(device)
            date = d[:, :, 0]

            y_pred, params = _hybrid_forward(model, x, oi, d, statics, snow_model, parameter_limits,
                                             device, use_statics=use_statics, static_stats=static_stats)

            loss = F.mse_loss(oo, y_pred[:, -pred_length:])

            loss_avg += loss.item()

            obs.append(oo[:, -pred_length:].cpu().numpy())
            preds.append(y_pred[:, -pred_length:].cpu().numpy())
            dates.append(date[:, -pred_length:].cpu().numpy())
            param.append(params.permute(2, 0, 1).cpu().numpy())

            pbar.update(1)
            pbar.set_postfix(loss=loss.item())

    obs = np.concatenate(obs, axis=0)
    preds = np.concatenate(preds, axis=0)
    dates = np.concatenate(dates, axis=0)
    
    return loss_avg / len(dataloader), obs, preds, dates, param


def train_and_evaluate(model, 
                       optimizer, 
                       train_loader, 
                       snow_model, 
                       lim, 
                       save_path='../experiment_states', 
                       experiment_name='dummy_name', 
                       num_epochs=10,
                       val_loader=None, 
                       device='cuda:7',
                       use_statics=False,
                       static_stats=None):
    
    """Training and evaluation loop."""

    history = {'train_loss': [], 'val_loss': []}
    best_val_loss = float('inf')  # initialize loss to infinity
    best_model_path = f"{save_path}/{experiment_name}.pth"

    for epoch in range(num_epochs):
        # Training and eval

        train_loss = train(model, optimizer, train_loader, snow_model, lim, device=device,
                           use_statics=use_statics, static_stats=static_stats)
        val_loss, _, _, _, _ = evaluate(model, optimizer, val_loader, snow_model, lim, device=device,
                                        use_statics=use_statics, static_stats=static_stats)
        history['val_loss'].append(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)  
            print(f"Best model saved at epoch {epoch + 1} with Val Loss: {val_loss:.4f}")

        history['train_loss'].append(train_loss)

        print(f"Epoch {epoch + 1}/{num_epochs}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")
        torch.save(model.state_dict(), best_model_path)  

    return history

def initialize_optimizer(model):
    return Adam(model.parameters(), lr=0.001)

def randomized_cluster_spatial_holdout(
    model_class,
    dataset_class, 
    cluster_assignments,
    snow_model,
    epochs,
    optimizer_fn,
    batch_size=1024,
    save_path="../experiment_states",
    device="cuda:7",
    limits=None,
    model_args=None,
    experiment_name="spatial_holdout",
    pred_length=15,
    early_stopping_patience=3,
    min_delta=1e-6,
    STATION_METADATA=None,
    use_statics=True
):
    """
    Cluster-based spatial holdout cross-validation.
    Trains one model per cluster, using that cluster as test set.
    """
    
    os.makedirs(save_path, exist_ok=True)
    
    # Get all unique clusters
    unique_clusters = sorted(cluster_assignments['cluster'].unique())
    print(f"Training on {len(unique_clusters)} clusters: {unique_clusters}")
    
    results_all = []
    
    for test_cluster in unique_clusters:
        exp_name = f"{experiment_name}_test_cluster{test_cluster}"
        
        print(f"\n{'='*60}")
        print(f"Training with cluster {test_cluster} as test")
        print(f"{'='*60}")
        
        test_sites = cluster_assignments[cluster_assignments['cluster'] == test_cluster]['site_id'].tolist()
        train_all_sites = cluster_assignments[cluster_assignments['cluster'] != test_cluster]['site_id'].tolist()
        
        np.random.seed(42)
        np.random.shuffle(train_all_sites)
        n_val = len(train_all_sites) // 5
        val_sites = train_all_sites[:n_val]
        train_sites = train_all_sites[n_val:]
        
        print(f"Train: {len(train_sites)}, Val: {len(val_sites)}, Test: {len(test_sites)}")
        
        train_dataset = dataset_class(
            basins=train_sites,
            seq_length=365,
            period='train',
            stride=5,
            pred_length=pred_length,
            train_ratio=1.0,
            metadata=STATION_METADATA
        )
        
        val_dataset = dataset_class(
            basins=val_sites,
            seq_length=365,
            period='train',
            stride=5,
            pred_length=pred_length,
            train_ratio=1.0,
            metadata=STATION_METADATA,
            means=train_dataset.get_means(),  # normalize with training-site stats
            stds=train_dataset.get_stds()
        )
        
        test_dataset = dataset_class(
            basins=test_sites,
            seq_length=365,
            period='train',
            stride=5,
            pred_length=pred_length,
            train_ratio=1.0,
            metadata=STATION_METADATA,
            means=train_dataset.get_means(),  # normalize with training-site stats
            stds=train_dataset.get_stds()
        )
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        # training-set mean/std of the static attributes (lat, elev) for the LSTM input;
        # SNOW-17 always receives the raw per-sample lat/elev
        static_stats = compute_static_stats(train_dataset.statics) if use_statics else None
        model = model_class(**{**model_args, 'static_size': 2 if use_statics else 0}).to(device)
        optimizer = optimizer_fn(model)
        
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        best_epoch = -1
        patience_counter = 0
        
        for epoch in range(epochs):
            train_loss = train(
                model=model,
                optimizer=optimizer,
                dataloader=train_loader,
                snow_model=snow_model,
                parameter_limits=limits,
                pred_length=pred_length,
                device=device,
                use_statics=use_statics,
                static_stats=static_stats
            )
            train_losses.append(train_loss)
            
            val_loss, _, _, _, _ = evaluate(
                model=model,
                optimizer=optimizer,
                dataloader=val_loader,
                snow_model=snow_model,
                parameter_limits=limits,
                pred_length=pred_length,
                device=device,
                use_statics=use_statics,
                static_stats=static_stats
            )
            val_losses.append(val_loss)
            
            if epoch % 20 == 0 or epoch < 5:
                print(f"  Epoch {epoch+1}: Train {train_loss:.6f}, Val {val_loss:.6f}")
            
            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                best_epoch = epoch
                patience_counter = 0
                
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'static_stats': static_stats,
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                }, f"{save_path}/{exp_name}_best.pth")
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break
        
        checkpoint = torch.load(f"{save_path}/{exp_name}_best.pth")
        model.load_state_dict(checkpoint['model_state_dict'])
        
        test_loss, test_obs, test_preds, test_dates, test_params = evaluate(
            model=model,
            optimizer=optimizer,
            dataloader=test_loader,
            snow_model=snow_model,
            parameter_limits=limits,
            pred_length=pred_length,
            device=device,
            use_statics=use_statics,
            static_stats=static_stats
        )
        
        print(f"  Test Loss: {test_loss:.6f}")
        
        np.savez(f"{save_path}/{exp_name}_test_results.npz",
                obs=test_obs, preds=test_preds, test_loss=test_loss)
        
        with open(f"{save_path}/{exp_name}_test_dates.pkl", 'wb') as f:
            pickle.dump(test_dates, f)
        with open(f"{save_path}/{exp_name}_test_params.pkl", 'wb') as f:
            pickle.dump(test_params, f)
        
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, label='Train', linewidth=2)
        plt.plot(val_losses, label='Val', linewidth=2)
        plt.axvline(x=best_epoch, color='r', linestyle='--', alpha=0.7)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'{exp_name}')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.savefig(f"{save_path}/{exp_name}_curves.png", dpi=150)
        plt.close()
        
        results_all.append({
            'test_cluster': test_cluster,
            'test_loss': test_loss,
            'best_val_loss': best_val_loss,
            'best_epoch': best_epoch,
            'total_epochs': len(train_losses),
            'n_test_sites': len(test_sites)
        })
    
    summary_df = pd.DataFrame(results_all)
    summary_df.to_csv(f"{save_path}/{experiment_name}_all_results.csv", index=False)
    
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Average test loss: {summary_df['test_loss'].mean():.6f}")
    for cluster in unique_clusters:
        cluster_loss = summary_df[summary_df['test_cluster']==cluster]['test_loss'].values[0]
        print(f"Cluster {cluster} as test: {cluster_loss:.6f}")
    
    return results_all

def temporal_site_individual_training(
    model_class,
    dataset,
    snow_model,
    epochs,
    optimizer_fn,
    batch_size=1024,
    save_path="../experiment_states",
    device="cuda:7",
    limits=None,
    model_args=None,
    experiment_name="temporal_individual",
    pred_length=15,
    temporal_split=(0.7, 0.15, 0.15),  # train, val, test ratios
    early_stopping_patience=15,  # Stop if no improvement for 15 epochs
    min_delta=1e-6,  # Minimum change to qualify as improvement
    use_statics=True  # feed normalized lat/elev to the LSTM
):


    # Validate temporal split
    if abs(sum(temporal_split) - 1.0) > 1e-6:
        raise ValueError(f"Temporal split ratios must sum to 1.0, got {sum(temporal_split)}")
    
    train_ratio, val_ratio, test_ratio = temporal_split
    
    # Create timestamped results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = f"{save_path}/temporal_individual_{experiment_name}_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)
    
    print(f"Results will be saved to: {results_dir}")
    print(f"Temporal split: Train {train_ratio:.1%}, Val {val_ratio:.1%}, Test {test_ratio:.1%}")
    print(f"Early stopping: Patience={early_stopping_patience}, Min delta={min_delta}")
    
    # Get all sites from dataset
    all_sites = dataset.basins
    n_sites = len(all_sites)
    
    print(f"Training individual models for {n_sites} sites")
    
    # Results
    results = {
        'site_id': [],
        'best_epoch': [],
        'best_val_loss': [],
        'best_train_loss': [],
        'test_loss': [],
        'stopped_early': [],
        'total_epochs': []
    }
    
    # Process each site individually
    for site_idx, site_id in enumerate(all_sites):
        print(f"\n{'='*60}")
        print(f"Site {site_idx + 1}/{n_sites}: {site_id}")
        print(f"{'='*60}")
        
        try:
            # Create individual datasets 
            train_dataset = TemporalSnotelDataset(
                basins=[site_id],
                path=dataset.path,
                seq_length=dataset.seq_length,
                period='train',
                stride=dataset.stride,
                pred_length=dataset.pred_length,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                metadata=dataset.metadata
            )
            
            val_dataset = TemporalSnotelDataset(
                basins=[site_id],
                path=dataset.path,
                seq_length=dataset.seq_length,
                period='val',
                stride=dataset.stride,
                pred_length=dataset.pred_length,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                metadata=dataset.metadata,
                means=train_dataset.get_means(),
                stds=train_dataset.get_stds()
            )
            
            test_dataset = TemporalSnotelDataset(
                basins=[site_id],
                path=dataset.path,
                seq_length=dataset.seq_length,
                period='test',
                stride=dataset.stride,
                pred_length=dataset.pred_length,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                metadata=dataset.metadata,
                means=train_dataset.get_means(),
                stds=train_dataset.get_stds()
            )
            
            print(f"Dataset sizes - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
            
            # Skip sites with insufficient data
            if len(train_dataset) == 0 or len(val_dataset) == 0 or len(test_dataset) == 0:
                print(f"Skipping site {site_id} - insufficient data after temporal split")
                continue
            
            # dataloaders for train, val, and test
            train_loader = DataLoader(train_dataset, batch_size=min(batch_size, len(train_dataset)), shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=min(batch_size, len(val_dataset)), shuffle=False)
            test_loader = DataLoader(test_dataset, batch_size=min(batch_size, len(test_dataset)), shuffle=False)
            
            # Initialize model and optimizer for this site
            # training-set mean/std of the static attributes (lat, elev) for the LSTM input;
            # SNOW-17 always receives the raw per-sample lat/elev
            static_stats = compute_static_stats(train_dataset.statics) if use_statics else None
            model = model_class(**{**model_args, 'static_size': 2 if use_statics else 0}).to(device)
            optimizer = optimizer_fn(model)
            
            # losses tracking
            train_losses = []
            val_losses = []
            
            best_val_loss = float('inf')
            best_train_loss = float('inf')
            best_epoch = -1
            
            # Early stopping variables
            patience_counter = 0
            stopped_early = False
            
            # Training loop
            print(f"Starting training for site {site_id}...")
            for epoch in range(epochs):
                # Train
                train_loss = train(
                    model=model,
                    optimizer=optimizer,
                    dataloader=train_loader,
                    snow_model=snow_model,
                    parameter_limits=limits,
                    pred_length=pred_length,
                    device=device,
                    use_statics=use_statics,
                    static_stats=static_stats
                )
                train_losses.append(train_loss)
                
                # Validate
                val_loss, _, _, _, _ = evaluate(
                    model=model,
                    optimizer=optimizer,
                    dataloader=val_loader,
                    snow_model=snow_model,
                    parameter_limits=limits,
                    pred_length=pred_length,
                    device=device,
                    use_statics=use_statics,
                    static_stats=static_stats
                )
                val_losses.append(val_loss)
                
                print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
                
                # Check for improvement
                if val_loss < best_val_loss - min_delta:
                    best_val_loss = val_loss
                    best_train_loss = train_loss
                    best_epoch = epoch
                    patience_counter = 0  # the patience counter
                    
                    # Save best model for this site
                    torch.save({
                        'site_id': site_id,
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'static_stats': static_stats,
                        'optimizer_state_dict': optimizer.state_dict(),
                        'train_loss': train_loss,
                        'val_loss': val_loss,
                        'model_args': model_args
                    }, f"{results_dir}/site_{site_id}_best_model.pth")
                    
                    print(f"★ Saved best model at epoch {epoch+1} with val_loss: {val_loss:.6f}")
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping_patience:
                        print(f"Early stopping triggered at epoch {epoch+1} (patience: {early_stopping_patience})")
                        stopped_early = True
                        break
            
            # Save final model for this site
            torch.save({
                'site_id': site_id,
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'static_stats': static_stats,
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_losses[-1],
                'val_loss': val_losses[-1],
                'model_args': model_args
            }, f"{results_dir}/site_{site_id}_final_model.pth")
            
            # Save loss history for this site
            loss_history = pd.DataFrame({
                'epoch': range(1, len(train_losses) + 1),
                'train_loss': train_losses,
                'val_loss': val_losses
            })
            loss_history.to_csv(f"{results_dir}/site_{site_id}_loss_history.csv", index=False)
            
            # Evaluate best model on test set
            checkpoint = torch.load(f"{results_dir}/site_{site_id}_best_model.pth")
            model.load_state_dict(checkpoint['model_state_dict'])
            
            test_loss, test_obs, test_preds, test_dates, test_params = evaluate(
                model=model,
                optimizer=optimizer,
                dataloader=test_loader,
                snow_model=snow_model,
                parameter_limits=limits,
                pred_length=pred_length,
                device=device,
                use_statics=use_statics,
                static_stats=static_stats
            )
            
            early_stop_msg = " (Early Stopped)" if stopped_early else ""
            print(f"Test Loss for Site {site_id}: {test_loss:.6f}{early_stop_msg}")
            
            # Save test predictions and results
            np.savez(
                f"{results_dir}/site_{site_id}_test_results.npz",
                obs=test_obs,
                preds=test_preds,
                test_loss=test_loss
            )
            
            # Save test dates and parameters separately
            with open(f"{results_dir}/site_{site_id}_test_dates.pkl", 'wb') as f:
                pickle.dump(test_dates, f)
            with open(f"{results_dir}/site_{site_id}_test_params.pkl", 'wb') as f:
                pickle.dump(test_params, f)
            
            # Loss curves
            plt.figure(figsize=(12, 8))
            plt.subplot(2, 1, 1)
            plt.plot(range(1, len(train_losses)+1), train_losses, label='Train Loss', linewidth=2)
            plt.plot(range(1, len(val_losses)+1), val_losses, label='Validation Loss', linewidth=2)
            plt.axvline(x=best_epoch+1, color='r', linestyle='--', alpha=0.7, label=f'Best Model (Epoch {best_epoch+1})')
            if stopped_early:
                plt.axvline(x=len(train_losses), color='orange', linestyle=':', alpha=0.7, label=f'Early Stop (Epoch {len(train_losses)})')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            title_suffix = f" - Early Stopped at Epoch {len(train_losses)}" if stopped_early else ""
            plt.title(f'Site {site_id} - Training Curves{title_suffix}')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # Add a subplot showing the final losses
            plt.subplot(2, 1, 2)
            categories = ['Train', 'Validation', 'Test']
            losses = [best_train_loss, best_val_loss, test_loss]
            colors = ['blue', 'orange', 'red']
            plt.bar(categories, losses, color=colors, alpha=0.7)
            plt.ylabel('Loss')
            plt.title(f'Final Losses - Best Model (Epoch {best_epoch+1})')
            plt.grid(True, alpha=0.3, axis='y')
            for i, v in enumerate(losses):
                plt.text(i, v + max(losses) * 0.01, f'{v:.6f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(f"{results_dir}/site_{site_id}_training_curves.png", dpi=300, bbox_inches='tight')
            plt.close()
            
            # Store results for this site
            results['site_id'].append(site_id)
            results['best_epoch'].append(best_epoch)
            results['best_val_loss'].append(best_val_loss)
            results['best_train_loss'].append(best_train_loss)
            results['test_loss'].append(test_loss)
            results['stopped_early'].append(stopped_early)
            results['total_epochs'].append(len(train_losses))
            
        except Exception as e:
            print(f"Error processing site {site_id}: {str(e)}")
            continue
    
    # Save overall results summary
    summary = pd.DataFrame({
        'site_id': results['site_id'],
        'best_epoch': results['best_epoch'],
        'best_train_loss': results['best_train_loss'],
        'best_val_loss': results['best_val_loss'],
        'test_loss': results['test_loss'],
        'stopped_early': results['stopped_early'],
        'total_epochs': results['total_epochs']
    })
    summary.to_csv(f"{results_dir}/experiment_summary.csv", index=False)
    
    # Save experiment configuration
    config = {
        'experiment_name': experiment_name,
        'timestamp': timestamp,
        'temporal_split': temporal_split,
        'n_sites': len(all_sites),
        'epochs': epochs,
        'batch_size': batch_size,
        'pred_length': pred_length,
        'device': device,
        'model_args': model_args,
        'early_stopping_patience': early_stopping_patience,
        'min_delta': min_delta
    }
    
    with open(f"{results_dir}/experiment_config.json", 'w') as f:
        json.dump(config, f, indent=2, default=str)
    
    # Print final summary
    print(f"\n{'='*80}")
    print(f"TEMPORAL SITE-INDIVIDUAL TRAINING COMPLETE")
    print(f"{'='*80}")
    print(f"Results saved to: {results_dir}")
    print(f"Total sites processed: {len(results['site_id'])}")
    
    if len(results['site_id']) > 0:
        early_stopped_count = sum(results['stopped_early'])
        avg_epochs = np.mean(results['total_epochs'])
        
        print(f"Sites that stopped early: {early_stopped_count}/{len(results['site_id'])} ({early_stopped_count/len(results['site_id'])*100:.1f}%)")
        print(f"Average epochs trained: {avg_epochs:.1f}")
        print(f"Average Test Loss: {summary['test_loss'].mean():.6f} ± {summary['test_loss'].std():.6f}")
        print(f"Best performing site: {summary.loc[summary['test_loss'].idxmin(), 'site_id']} (Loss: {summary['test_loss'].min():.6f})")
        print(f"Worst performing site: {summary.loc[summary['test_loss'].idxmax(), 'site_id']} (Loss: {summary['test_loss'].max():.6f})")
    
    return results, results_dir

# this was created to test a specific cluster that was struggling to train

def test_cluster_from_csv(
    model_class,
    dataset_class,
    cluster_csv_path,     
    test_cluster,      
    snow_model,
    epochs,
    optimizer_fn,
    batch_size=1024,
    save_path="../experiment_states",
    device="cuda:0",
    limits=None,
    model_args=None,
    experiment_name="csv_cluster_test",
    pred_length=15,
    early_stopping_patience=15,
    min_delta=1e-6,
    STATION_METADATA=None,
    use_statics=True
):
    
    os.makedirs(save_path, exist_ok=True)
    
    print(f"Loading cluster assignments from: {cluster_csv_path}")
    print(f"Testing cluster {test_cluster} as holdout")
    
    # Load the cluster assignments from CSV
    cluster_assignments = pd.read_csv(cluster_csv_path)
    
    exp_name = f"{experiment_name}_test_cluster{test_cluster}"
    
    # Split sites based on cluster assignments
    test_sites = cluster_assignments[cluster_assignments['cluster'] == test_cluster]['site_id'].tolist()
    # If clusters are 0 or 1, only use those for training (exclude test_cluster)
    train_all_sites = cluster_assignments[
        (cluster_assignments['cluster'] != test_cluster)
        & (cluster_assignments['cluster'].isin([0, 1]))
    ]['site_id'].tolist()
    
    # Split training sites into train/val (80/20)
    np.random.seed(14)
    np.random.shuffle(train_all_sites)
    n_val = int(len(train_all_sites) * .2)
    val_sites = train_all_sites[:n_val]     
    train_sites = train_all_sites[n_val:]
    
    print(f"Train: {len(train_sites)} sites")
    print(f"Val: {len(val_sites)} sites") 
    print(f"Test: {len(test_sites)} sites")
    
    # Save site splits
    max_length = max(len(train_sites), len(val_sites), len(test_sites))
    splits_df = pd.DataFrame({
        'train_sites': train_sites + [None] * (max_length - len(train_sites)),
        'val_sites': val_sites + [None] * (max_length - len(val_sites)),
        'test_sites': test_sites + [None] * (max_length - len(test_sites))
    })
    splits_df.to_csv(f"{save_path}/{exp_name}_site_splits.csv", index=False)
    
    # Create datasets
    train_dataset = dataset_class(
        basins=train_sites,
        seq_length=365,
        period='train',
        stride=5,
        pred_length=pred_length,
        train_ratio=1.0,
        metadata=STATION_METADATA
    )
    
    val_dataset = dataset_class(
        basins=val_sites,
        seq_length=365,
        period='train',
        stride=5,
        pred_length=pred_length,
        train_ratio=1.0,
        metadata=STATION_METADATA,
        means=train_dataset.get_means(),  # normalize with training-site stats
        stds=train_dataset.get_stds()
    )
    
    test_dataset = dataset_class(
        basins=test_sites,
        seq_length=365,
        period='train',
        stride=5,
        pred_length=pred_length,
        train_ratio=1.0,
        metadata=STATION_METADATA,
        means=train_dataset.get_means(),  # normalize with training-site stats
        stds=train_dataset.get_stds()
    )
    
    # Create loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize model
    # training-set mean/std of the static attributes (lat, elev) for the LSTM input;
    # SNOW-17 always receives the raw per-sample lat/elev
    static_stats = compute_static_stats(train_dataset.statics) if use_statics else None
    model = model_class(**{**model_args, 'static_size': 2 if use_statics else 0}).to(device)
    optimizer = optimizer_fn(model)
    
    # Training tracking
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_epoch = -1
    patience_counter = 0
    
    print("Starting")
    
    # Training loop
    for epoch in range(epochs):
        # Train
        train_loss = train(
            model=model,
            optimizer=optimizer,
            dataloader=train_loader,
            snow_model=snow_model,
            parameter_limits=limits,
            pred_length=pred_length,
            device=device,
            use_statics=use_statics,
            static_stats=static_stats
        )
        train_losses.append(train_loss)
        
        # Validate
        val_loss, _, _, _, _ = evaluate(
            model=model,
            optimizer=optimizer,
            dataloader=val_loader,
            snow_model=snow_model,
            parameter_limits=limits,
            pred_length=pred_length,
            device=device,
            use_statics=use_statics,
            static_stats=static_stats
        )
        val_losses.append(val_loss)
        
        if epoch % 10 == 0 or epoch < 5:
            print(f"Epoch {epoch+1}: Train {train_loss:.6f}, Val {val_loss:.6f}")
        
        # Early stopping check
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'static_stats': static_stats,
                'train_loss': train_loss,
                'val_loss': val_loss,
            }, f"{save_path}/{exp_name}_best.pth")
            
            print(f"Best model saved at epoch {epoch+1}! Val Loss: {val_loss:.6f}")
            
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Test evaluation
    checkpoint = torch.load(f"{save_path}/{exp_name}_best.pth")
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_loss, test_obs, test_preds, test_dates, test_params = evaluate(
        model=model,
        optimizer=optimizer,
        dataloader=test_loader,
        snow_model=snow_model,
        parameter_limits=limits,
        pred_length=pred_length,
        device=device,
        use_statics=use_statics,
        static_stats=static_stats
    )
    
    print(f"Test Loss: {test_loss:.6f}")
    
    # Save results
    np.savez(f"{save_path}/{exp_name}_test_results.npz",
            obs=test_obs, preds=test_preds, test_loss=test_loss)
    
    with open(f"{save_path}/{exp_name}_test_dates.pkl", 'wb') as f:
        pickle.dump(test_dates, f)
    with open(f"{save_path}/{exp_name}_test_params.pkl", 'wb') as f:
        pickle.dump(test_params, f)
    
    # Loss curves
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train', linewidth=2)
    plt.plot(val_losses, label='Val', linewidth=2)
    plt.axvline(x=best_epoch, color='r', linestyle='--', alpha=0.7, label=f'Best (Epoch {best_epoch+1})')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'{exp_name} - Training Curves')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(f"{save_path}/{exp_name}_curves.png", dpi=150)
    plt.close()
    
    # Save summary
    results = {
        'experiment_name': exp_name,
        'test_cluster': test_cluster,
        'n_train_sites': len(train_sites),
        'n_val_sites': len(val_sites), 
        'n_test_sites': len(test_sites),
        'best_epoch': best_epoch,
        'best_val_loss': best_val_loss,
        'test_loss': test_loss,
        'total_epochs': len(train_losses)
    }
    
    summary_df = pd.DataFrame([results])
    summary_df.to_csv(f"{save_path}/{exp_name}_summary.csv", index=False)
    
    print("Training complete!")
    return results

