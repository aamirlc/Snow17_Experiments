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

from utils import get_julian_day

from temporal_dataset import TemporalSnotelDataset


def train(model, 
          optimizer, 
          dataloader, 
          snow_model, 
          parameter_limits, 
          pred_length=15,
          device='cuda:7'):

    """Training of an epoch."""

    model.train()
    criterion = nn.MSELoss()
    loss_avg = 0.0

    pbar = tqdm(total=len(dataloader), desc="Training", unit="batch")

    for i, (x, y, stations, d, oi, oo, statics) in enumerate(dataloader): # current plan: pass the statics along with the basin ids in the dataset class
            
        x, y = x.to(device), y.to(device).double()
        oi, oo = oi.to(device), oo.to(device).double()
        statics, stations = statics.to(device), stations.to(device)

        latitude, elevation = float((statics[0, 0].item())), float((statics[0, 1].item()))
        date = d[:, :, 0]
        jday = get_julian_day(date).to(device)

        optimizer.zero_grad() 

        params = model(x)
        scf, uadj, mfmax, mfmin, tipm, plwhc, pxtemp1, pxtemp2 = params.permute(2, 0, 1) # trying to estimate all the parameters of the snow model
        scf, uadj, mfmax, mfmin, tipm, plwhc, pxtemp1, pxtemp2 = (
            scf.to(device), uadj.to(device), mfmax.to(device),
            mfmin.to(device), tipm.to(device), plwhc.to(device),
            pxtemp1.to(device), pxtemp2.to(device)
        )

        # impose limits on the parameters

        scf = torch.sigmoid(scf) * (parameter_limits['scf'][1] - parameter_limits['scf'][0]) + parameter_limits['scf'][0]
        uadj = torch.sigmoid(uadj) * (parameter_limits['uadj'][1] - parameter_limits['uadj'][0]) + parameter_limits['uadj'][0]
        mfmax = torch.sigmoid(mfmax) * (parameter_limits['mfmax'][1] - parameter_limits['mfmax'][0]) + parameter_limits['mfmax'][0]
        mfmin = torch.sigmoid(mfmin) * (parameter_limits['mfmin'][1] - parameter_limits['mfmin'][0]) + parameter_limits['mfmin'][0]
        tipm = torch.sigmoid(tipm) * (parameter_limits['tipm'][1] - parameter_limits['tipm'][0]) + parameter_limits['tipm'][0]
        #nmf = torch.sigmoid(nmf) * (parameter_limits['nmf'][1] - parameter_limits['nmf'][0]) + parameter_limits['nmf'][0]
        plwhc = torch.sigmoid(plwhc) * (parameter_limits['plwhc'][1] - parameter_limits['plwhc'][0]) + parameter_limits['plwhc'][0]
        pxtemp1 = torch.sigmoid(pxtemp1) * (parameter_limits['pxtemp1'][1] - parameter_limits['pxtemp1'][0]) + parameter_limits['pxtemp1'][0]
        pxtemp2 = torch.sigmoid(pxtemp2) * (parameter_limits['pxtemp2'][1] - parameter_limits['pxtemp2'][0]) + parameter_limits['pxtemp2'][0]

        # all_params = torch.stack([uadj, mfmax, mfmin, tipm, nmf, plwhc, pxtemp1, pxtemp2], dim=-1)

        # param_change = (all_params[:, 1:, :] - all_params[:, :-1, :]) / (all_params[:, :-1, :] + 1e-5) # to avoid division by zero
        # penalty_mask = (param_change > 0.1).float() 
        # penalty = torch.sum(penalty_mask * param_change) * lambda_penalty

        y_pred = snow_model(jday, oi[:, :, 0], oi[:, :, -1], latitude, elevation, 24, scf, uadj, 0.0,
                                 mfmax, mfmin, tipm, 0.15, plwhc, pxtemp1, pxtemp2).to(device) 

        loss = F.mse_loss(oo, y_pred[:, -pred_length:]) # 30 days

        loss.backward()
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
             device='cuda:7'):
    
    """Validation of an epoch."""

    model.eval()
    criterion = nn.MSELoss()
    loss_avg = 0.0

    obs, preds, dates, param = [], [], [], []

    pbar = tqdm(total=len(dataloader), desc="Evaluation", unit="batch")

    with torch.no_grad():
        for i, (x, y, stations, d, oi, oo, statics) in enumerate(dataloader):
            x, y = x.to(device), y.to(device).double()
            oi, oo = oi.to(device), oo.to(device).double()
            statics, stations = statics.to(device), stations.to(device)

            latitude, elevation = float((statics[0, 0].item())), float((statics[0, 1].item()))
            date = d[:, :, 0]
            jday = get_julian_day(date).to(device)

            optimizer.zero_grad()

            params = model(x)
            scf, uadj, mfmax, mfmin, tipm, plwhc, pxtemp1, pxtemp2 = params.permute(2, 0, 1) # trying to estimate all the parameters of the snow model
            scf, uadj, mfmax, mfmin, tipm, plwhc, pxtemp1, pxtemp2 = (
                scf.to(device), uadj.to(device), mfmax.to(device),
                mfmin.to(device), tipm.to(device), plwhc.to(device),
                pxtemp1.to(device), pxtemp2.to(device)
            )
            
            # applying constraints on the parameters

            # shapes are (batch, seq)

            scf = torch.sigmoid(scf) * (parameter_limits['scf'][1] - parameter_limits['scf'][0]) + parameter_limits['scf'][0]
            uadj = torch.sigmoid(uadj) * (parameter_limits['uadj'][1] - parameter_limits['uadj'][0]) + parameter_limits['uadj'][0]
            mfmax = torch.sigmoid(mfmax) * (parameter_limits['mfmax'][1] - parameter_limits['mfmax'][0]) + parameter_limits['mfmax'][0]
            mfmin = torch.sigmoid(mfmin) * (parameter_limits['mfmin'][1] - parameter_limits['mfmin'][0]) + parameter_limits['mfmin'][0]
            tipm = torch.sigmoid(tipm) * (parameter_limits['tipm'][1] - parameter_limits['tipm'][0]) + parameter_limits['tipm'][0]
            #nmf = torch.sigmoid(nmf) * (parameter_limits['nmf'][1] - parameter_limits['nmf'][0]) + parameter_limits['nmf'][0]
            plwhc = torch.sigmoid(plwhc) * (parameter_limits['plwhc'][1] - parameter_limits['plwhc'][0]) + parameter_limits['plwhc'][0]
            pxtemp1 = torch.sigmoid(pxtemp1) * (parameter_limits['pxtemp1'][1] - parameter_limits['pxtemp1'][0]) + parameter_limits['pxtemp1'][0]
            pxtemp2 = torch.sigmoid(pxtemp2) * (parameter_limits['pxtemp2'][1] - parameter_limits['pxtemp2'][0]) + parameter_limits['pxtemp2'][0]

            y_pred = snow_model(jday, oi[:, :, 0], oi[:, :, -1], latitude, elevation, 24, scf, uadj, 0.0,
                                 mfmax, mfmin, tipm, 0.15, plwhc, pxtemp1, pxtemp2).to(device)

            loss = F.mse_loss(oo, y_pred[:, -pred_length:]) # 30 days

            loss_avg += loss.item()

            obs.append(oo[:, -pred_length:].cpu().numpy())
            preds.append(y_pred[:, -pred_length:].cpu().numpy()) #FIXME 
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
                       device='cuda:7'):
    
    """Training and evaluation loop."""

    history = {'train_loss': [], 'val_loss': []}
    best_val_loss = float('inf')  # initialize loss to infinity
    best_model_path = f"{save_path}/{experiment_name}.pth"

    for epoch in range(num_epochs):
        # Training and eval

        train_loss = train(model, optimizer, train_loader, snow_model, lim)
        val_loss, _, _ = evaluate(model, optimizer, val_loader, snow_model, lim)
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
    return Adam(model.parameters(), lr=0.0001)


def group_k_fold_training_non_cluster(
    model_class,         # LSTM
    dataset,             # PyTorch dataset
    snow_model,          # Differentiable Snow-17 model
    epochs,              # epochs for training 
    optimizer_fn,        # Function to initialize optimizer
    k_folds=5,           # Number of folds to ensure all sites are used as test once
    batch_size=1024,
    save_path="../experiment_states",
    device="cuda:7",
    limits=None,         # Parameter limits
    model_args=None,     # Model initialization arguments
    experiment_name="experiment",
    pred_length=15       # Prediction length parameter
):
    """
    Implements group k-fold cross-validation to ensure all sites are used for testing exactly once.
    Uses a 60/20/20 train/validation/test split.
    Tracks and saves performance metrics for each fold and epoch.
    """
    import os
    import pandas as pd
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    import matplotlib.pyplot as plt
    from sklearn.model_selection import GroupKFold
    
    # Create save directory if it doesn't exist
    os.makedirs(save_path, exist_ok=True)
    
    # Get all unique sites
    unique_sites = dataset.basins
    n_sites = len(unique_sites)
    
    # Prepare for group k-fold
    # Using GroupKFold to ensure each site appears in the test set exactly once
    gkf = GroupKFold(n_splits=k_folds)
    
    # Create a mapping of indices to site names for easier tracking
    site_indices = np.arange(n_sites)
    
    # Dictionary to store results
    results = {
        'fold': [],
        'train_sites': [],
        'val_sites': [],
        'test_sites': [],
        'epoch_train_loss': [],
        'epoch_val_loss': [],
        'best_epoch': [],
        'best_val_loss': [],
        'best_train_loss': []
    }
    
    # Prepare a DataFrame to save all site allocations
    all_allocations = pd.DataFrame({
        'site': unique_sites,
        'fold': -1,            # Will be filled with fold number
        'split': 'none'        # Will be filled with 'train', 'val', or 'test'
    })
    
    for fold, (train_val_idx, test_idx) in enumerate(gkf.split(site_indices, groups=site_indices)):
        print(f"\n{'='*50}")
        print(f"Fold {fold + 1}/{k_folds}")
        print(f"{'='*50}")
        
        # Extract test sites for this fold
        test_sites = [unique_sites[i] for i in test_idx]
        train_val_sites = [unique_sites[i] for i in train_val_idx]
        
        # Split train_val into train (75%) and validation (25%) to achieve 60/20/20 overall
        n_val = len(train_val_sites) // 4  # 25% of 80% = 20% overall
        
        # To ensure reproducibility, sort first then split
        train_val_sites.sort()
        val_sites = train_val_sites[:n_val]
        train_sites = train_val_sites[n_val:]
        
        # Update the allocations DataFrame
        for site in unique_sites:
            if site in test_sites:
                all_allocations.loc[all_allocations['site'] == site, ['fold', 'split']] = [fold, 'test']
            elif site in val_sites:
                all_allocations.loc[all_allocations['site'] == site, ['fold', 'split']] = [fold, 'val']
            elif site in train_sites:
                all_allocations.loc[all_allocations['site'] == site, ['fold', 'split']] = [fold, 'train']
        
        max_length = max(len(train_sites), len(val_sites), len(test_sites))

        # Create DataFrames with lists of equal length
        fold_allocations = pd.DataFrame({
            'train_sites': train_sites + [None] * (max_length - len(train_sites)),
            'val_sites': val_sites + [None] * (max_length - len(val_sites)),
            'test_sites': test_sites + [None] * (max_length - len(test_sites))
        })
        
        fold_allocations.to_csv(f"{save_path}/{experiment_name}_fold_{fold}_sites.csv", index=False)
        
        print(f"Train: {len(train_sites)} sites, Val: {len(val_sites)} sites, Test: {len(test_sites)} sites")
        
        # Create datasets for each split
        train_dataset = type(dataset)(
            basins=train_sites,
            seq_length=dataset.seq_length,
            period='train',
            stride=dataset.stride,
            pred_length=dataset.pred_length,
            train_ratio=dataset.train_ratio,
            metadata=dataset.metadata
        )
        
        val_dataset = type(dataset)(
            basins=val_sites,
            seq_length=dataset.seq_length,
            period='train',  # Using train period since custom splitting is done by sites
            stride=dataset.stride,
            pred_length=dataset.pred_length,
            train_ratio=dataset.train_ratio,
            metadata=dataset.metadata
        )
        
        test_dataset = type(dataset)(
            basins=test_sites,
            seq_length=dataset.seq_length,
            period='train',  # Using train period since custom splitting is done by sites
            stride=dataset.stride,
            pred_length=dataset.pred_length,
            train_ratio=dataset.train_ratio,
            metadata=dataset.metadata
        )
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        # Initialize model and optimizer
        model = model_class(**model_args).to(device)
        optimizer = optimizer_fn(model)
        
        # Track losses for each epoch
        train_losses = []
        val_losses = []
        
        best_val_loss = float('inf')
        best_train_loss = float('inf')
        best_epoch = -1
        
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
                device=device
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
                device=device
            )
            val_losses.append(val_loss)
            
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
            
            # Save model if it's the best so far (using a combination of train and val loss)
            # This strategy helps avoid overfitting while ensuring the model performs well on training data
            combined_metric = val_loss * 0.7 + train_loss * 0.3  # Weighted combination
            best_combined_metric = best_val_loss * 0.7 + best_train_loss * 0.3
            
            if combined_metric < best_combined_metric:
                best_val_loss = val_loss
                best_train_loss = train_loss
                best_epoch = epoch
                
                # Save best model for this fold
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                }, f"{save_path}/{experiment_name}_fold_{fold}_best.pth")
                
                print(f"Saved best model at epoch {epoch+1} with val_loss: {val_loss:.6f}, train_loss: {train_loss:.6f}")
        
        # Save final model for this fold
        torch.save({
            'epoch': epochs - 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_losses[-1],
            'val_loss': val_losses[-1],
        }, f"{save_path}/{experiment_name}_fold_{fold}_final.pth")
        
        # Evaluate best model on test set
        # First load the best model
        checkpoint = torch.load(f"{save_path}/{experiment_name}_fold_{fold}_best.pth")
        model.load_state_dict(checkpoint['model_state_dict'])
        
        test_loss, test_obs, test_preds, test_dates = evaluate(
            model=model,
            optimizer=optimizer,
            dataloader=test_loader,
            snow_model=snow_model,
            parameter_limits=limits,
            pred_length=pred_length,
            device=device
        )
        
        print(f"Test Loss for Fold {fold+1}: {test_loss:.6f}")
        
        # Save test predictions for later analysis
        # Save test predictions for later analysis
        # Instead of trying to save test_dates directly in the .npz file
        np.savez(
            f"{save_path}/{experiment_name}_fold_{fold}_test_results.npz",
            obs=test_obs,
            preds=test_preds
            # Remove dates from here
        )

        # Save dates separately using pickle (which can handle complex structures)
        import pickle
        with open(f"{save_path}/{experiment_name}_fold_{fold}_test_dates.pkl", 'wb') as f:
            pickle.dump(test_dates, f)
        
        # Plot and save training curves
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, epochs+1), train_losses, label='Train Loss')
        plt.plot(range(1, epochs+1), val_losses, label='Validation Loss')
        plt.axvline(x=best_epoch+1, color='r', linestyle='--', label=f'Best Model (Epoch {best_epoch+1})')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'Fold {fold+1} Training and Validation Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig(f"{save_path}/{experiment_name}_fold_{fold}_loss_curve.png")
        plt.close()
        
        # Store results for this fold
        results['fold'].append(fold)
        results['train_sites'].append(train_sites)
        results['val_sites'].append(val_sites)
        results['test_sites'].append(test_sites)
        results['epoch_train_loss'].append(train_losses)
        results['epoch_val_loss'].append(val_losses)
        results['best_epoch'].append(best_epoch)
        results['best_val_loss'].append(best_val_loss)
        results['best_train_loss'].append(best_train_loss)
    
    # Save all site allocations
    all_allocations.to_csv(f"{save_path}/{experiment_name}_all_site_allocations.csv", index=False)
    
    # Save overall results summary
    summary = pd.DataFrame({
        'fold': results['fold'],
        'best_epoch': results['best_epoch'],
        'best_train_loss': results['best_train_loss'],
        'best_val_loss': results['best_val_loss'],
        'n_train_sites': [len(sites) for sites in results['train_sites']],
        'n_val_sites': [len(sites) for sites in results['val_sites']],
        'n_test_sites': [len(sites) for sites in results['test_sites']]
    })
    summary.to_csv(f"{save_path}/{experiment_name}_summary.csv", index=False)
    
    # Plot overall performance across folds
    plt.figure(figsize=(12, 6))
    x = range(1, k_folds+1)
    plt.bar(x, summary['best_train_loss'], width=0.4, label='Best Train Loss', alpha=0.7)
    plt.bar([i+0.4 for i in x], summary['best_val_loss'], width=0.4, label='Best Val Loss', alpha=0.7)
    plt.xlabel('Fold')
    plt.ylabel('Loss')
    plt.title(f'{experiment_name} - Performance Across {k_folds} Folds')
    plt.xticks([i+0.2 for i in x], [f'Fold {i}' for i in x])
    plt.legend()
    plt.grid(True, axis='y')
    plt.savefig(f"{save_path}/{experiment_name}_fold_comparison.png")
    plt.close()
    
    print(f"\nCross-Validation Complete")
    print(f"Average Best Train Loss: {summary['best_train_loss'].mean():.6f}")
    print(f"Average Best Validation Loss: {summary['best_val_loss'].mean():.6f}")
    
    return results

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
    temporal_split=(0.6, 0.2, 0.2),  # train, val, test ratios
    early_stopping_patience=15,  # Stop if no improvement for 15 epochs
    min_delta=1e-6  # Minimum change to qualify as improvement
):
    """
    Train individual models for each site using temporal splitting.
    Each site gets its own model trained on 60% of its temporal data,
    validated on 20%, and tested on the remaining 20%.
    
    Added early stopping with configurable patience to prevent overfitting.
    """
    import os
    import pandas as pd
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    import matplotlib.pyplot as plt
    from datetime import datetime
    import json
    import pickle
    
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
    
    # Results storage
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
            # Create individual datasets for this site with temporal splitting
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
                print(f"⚠️  Skipping site {site_id} - insufficient data after temporal split")
                continue
            
            # Create data loaders
            train_loader = DataLoader(train_dataset, batch_size=min(batch_size, len(train_dataset)), shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=min(batch_size, len(val_dataset)), shuffle=False)
            test_loader = DataLoader(test_dataset, batch_size=min(batch_size, len(test_dataset)), shuffle=False)
            
            # Initialize model and optimizer for this site
            model = model_class(**model_args).to(device)
            optimizer = optimizer_fn(model)
            
            # Track losses for each epoch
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
                    device=device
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
                    device=device
                )
                val_losses.append(val_loss)
                
                print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
                
                # Check for improvement
                if val_loss < best_val_loss - min_delta:
                    best_val_loss = val_loss
                    best_train_loss = train_loss
                    best_epoch = epoch
                    patience_counter = 0  # Reset patience counter
                    
                    # Save best model for this site
                    torch.save({
                        'site_id': site_id,
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'train_loss': train_loss,
                        'val_loss': val_loss,
                        'model_args': model_args
                    }, f"{results_dir}/site_{site_id}_best_model.pth")
                    
                    print(f"★ Saved best model at epoch {epoch+1} with val_loss: {val_loss:.6f}")
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping_patience:
                        print(f"🛑 Early stopping triggered at epoch {epoch+1} (patience: {early_stopping_patience})")
                        stopped_early = True
                        break
            
            # Save final model for this site
            torch.save({
                'site_id': site_id,
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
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
                device=device
            )
            
            early_stop_msg = " (Early Stopped)" if stopped_early else ""
            print(f"✓ Test Loss for Site {site_id}: {test_loss:.6f}{early_stop_msg}")
            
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
            
            # Plot and save training curves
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
            print(f"❌ Error processing site {site_id}: {str(e)}")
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
