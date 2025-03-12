import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import json

from snotel_dataset import SnotelDataset
from torch.optim import Adam
import torch.nn as nn
from torch.nn import functional as F

from torch.utils.data import DataLoader
from sklearn.model_selection import KFold, train_test_split

from utils import get_julian_day


def train(model, 
          optimizer, 
          dataloader, 
          snow_model, 
          parameter_limits, 
          pred_length=15,
          device='cuda'):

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
        uadj, mfmax, mfmin, tipm, nmf, plwhc, pxtemp1, pxtemp2 = params.permute(2, 0, 1) # trying to estimate all the parameters of the snow model
        uadj, mfmax, mfmin, tipm, nmf, plwhc, pxtemp1, pxtemp2 = (
            uadj.to(device), mfmax.to(device),
            mfmin.to(device), tipm.to(device), nmf.to(device), plwhc.to(device),
            pxtemp1.to(device), pxtemp2.to(device)
        )

        # impose limits on the parameters

        uadj = torch.sigmoid(uadj) * (parameter_limits['uadj'][1] - parameter_limits['uadj'][0]) + parameter_limits['uadj'][0]
        mfmax = torch.sigmoid(mfmax) * (parameter_limits['mfmax'][1] - parameter_limits['mfmax'][0]) + parameter_limits['mfmax'][0]
        mfmin = torch.sigmoid(mfmin) * (parameter_limits['mfmin'][1] - parameter_limits['mfmin'][0]) + parameter_limits['mfmin'][0]
        tipm = torch.sigmoid(tipm) * (parameter_limits['tipm'][1] - parameter_limits['tipm'][0]) + parameter_limits['tipm'][0]
        nmf = torch.sigmoid(nmf) * (parameter_limits['nmf'][1] - parameter_limits['nmf'][0]) + parameter_limits['nmf'][0]
        plwhc = torch.sigmoid(plwhc) * (parameter_limits['plwhc'][1] - parameter_limits['plwhc'][0]) + parameter_limits['plwhc'][0]
        pxtemp1 = torch.sigmoid(pxtemp1) * (parameter_limits['pxtemp1'][1] - parameter_limits['pxtemp1'][0]) + parameter_limits['pxtemp1'][0]
        pxtemp2 = torch.sigmoid(pxtemp2) * (parameter_limits['pxtemp2'][1] - parameter_limits['pxtemp2'][0]) + parameter_limits['pxtemp2'][0]

        # all_params = torch.stack([uadj, mfmax, mfmin, tipm, nmf, plwhc, pxtemp1, pxtemp2], dim=-1)

        # param_change = (all_params[:, 1:, :] - all_params[:, :-1, :]) / (all_params[:, :-1, :] + 1e-5) # to avoid division by zero
        # penalty_mask = (param_change > 0.1).float() 
        # penalty = torch.sum(penalty_mask * param_change) * lambda_penalty

        y_pred = snow_model(jday, oi[:, :, 0], oi[:, :, -1], latitude, elevation, 24, 1.0, uadj, 1.0,
                                 mfmax, mfmin, tipm, nmf, plwhc, pxtemp1, pxtemp2).to(device) 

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
            uadj, mfmax, mfmin, tipm, nmf, plwhc, pxtemp1, pxtemp2 = params.permute(2, 0, 1) # trying to estimate all the parameters of the snow model
            uadj, mfmax, mfmin, tipm, nmf, plwhc, pxtemp1, pxtemp2 = (
                uadj.to(device), mfmax.to(device),
                mfmin.to(device), tipm.to(device), nmf.to(device), plwhc.to(device),
                pxtemp1.to(device), pxtemp2.to(device))
            
            # applying constraints on the parameters

            # shapes are (batch, seq)

            uadj = torch.sigmoid(uadj) * (parameter_limits['uadj'][1] - parameter_limits['uadj'][0]) + parameter_limits['uadj'][0]
            mfmax = torch.sigmoid(mfmax) * (parameter_limits['mfmax'][1] - parameter_limits['mfmax'][0]) + parameter_limits['mfmax'][0]
            mfmin = torch.sigmoid(mfmin) * (parameter_limits['mfmin'][1] - parameter_limits['mfmin'][0]) + parameter_limits['mfmin'][0]
            tipm = torch.sigmoid(tipm) * (parameter_limits['tipm'][1] - parameter_limits['tipm'][0]) + parameter_limits['tipm'][0]
            nmf = torch.sigmoid(nmf) * (parameter_limits['nmf'][1] - parameter_limits['nmf'][0]) + parameter_limits['nmf'][0]
            plwhc = torch.sigmoid(plwhc) * (parameter_limits['plwhc'][1] - parameter_limits['plwhc'][0]) + parameter_limits['plwhc'][0]
            pxtemp1 = torch.sigmoid(pxtemp1) * (parameter_limits['pxtemp1'][1] - parameter_limits['pxtemp1'][0]) + parameter_limits['pxtemp1'][0]
            pxtemp2 = torch.sigmoid(pxtemp2) * (parameter_limits['pxtemp2'][1] - parameter_limits['pxtemp2'][0]) + parameter_limits['pxtemp2'][0]

            y_pred = snow_model(jday, oi[:, :, 0], oi[:, :, -1], latitude, elevation, 24, 1.0, uadj, 1.0,
                                 mfmax, mfmin, tipm, nmf, plwhc, pxtemp1, pxtemp2).to(device)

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
    return Adam(model.parameters(), lr=0.001)

# def kfold_training(
#     model_class,   # LSTM
#     dataset,    # PyTorch dataset
#     snow_model,    # Differentiable Snow-17 model
#     epochs,   # epochs for training 
#     optimizer_fn,  # Function to initialize optimizer
#     k_folds=10,    # Number of cross-validation folds
#     batch_size=1024,
#     save_path="../experiment_states",
#     device="cuda",
#     limits=None, 
#     model_args=None, 
#     experiment_name="experiment",
# ):
    
#     initial_fold_loss = float('inf')
#     best_fold = 0

#     unique_sites = dataset.basins

#     train_val_sites, test_sites = train_test_split(unique_sites, test_size=0.2, random_state=42)

#     pd.DataFrame(test_sites).to_csv(f"{save_path}/test_sites.csv", index=False)
    
#     kfold = KFold(n_splits=k_folds, shuffle=True, random_state=42)

#     results = {'fold_train_loss': [], 'fold_val_loss': [],
#                'avg_train_loss': 0, 'avg_val_loss': 0}

#     for fold, (train_idx, val_idx) in enumerate(kfold.split(train_val_sites)):
        
#         print(f"Fold {fold + 1}/{k_folds}")

#         train_basins = [train_val_sites[i] for i in train_idx]
#         val_basins = [train_val_sites[i] for i in val_idx]

#         train_dataset = SnotelDataset(basins=train_basins,
#                                         seq_length=dataset.seq_length,
#                                         period='train',
#                                         stride=dataset.stride,
#                                         pred_length=dataset.pred_length,
#                                         train_ratio=dataset.train_ratio,
#                                         metadata=dataset.metadata)
        
#         val_dataset = SnotelDataset(basins=val_basins,
#                                         seq_length=dataset.seq_length,
#                                         period='train',  # since my dataset ha in-built temporal splitting, I need to avoid that here
#                                         stride=dataset.stride,
#                                         pred_length=dataset.pred_length,
#                                         train_ratio=dataset.train_ratio,
#                                         metadata=dataset.metadata)

#         train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
#         val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)      

#         # initialize model and optimizer
#         model = model_class(**model_args).to(device)  # reinitialize model for each fold
#         optimizer = optimizer_fn(model)

#         # train and evaluate for this fold
#         history = train_and_evaluate(
#             model=model,
#             optimizer=optimizer,
#             train_loader=train_loader,
#             val_loader=val_loader,
#             snow_model=snow_model,
#             lim=limits,
#             num_epochs=epochs,
#             device=device, 
#             experiment_name=f'{experiment_name}_fold_{fold}',
#         )

#         # Track average losses for this fold
#         avg_train_loss = sum(history['train_loss']) / len(history['train_loss'])
#         avg_val_loss = sum(history['val_loss']) / len(history['val_loss'])
#         results['fold_train_loss'].append(avg_train_loss)
#         results['fold_val_loss'].append(avg_val_loss)

#         print(f"Fold {fold + 1}: Avg Train Loss = {avg_train_loss:.4f}, Avg Val Loss = {avg_val_loss:.4f}")

#         if results['fold_val_loss'][-1] < initial_fold_loss:
#             initial_fold_loss = results['fold_val_loss'][-1]
#             best_fold = fold
#             torch.save(model.state_dict(), f"{save_path}/{experiment_name}_best_fold_{best_fold}.pth")
        
#         torch.save(model.state_dict(), f"{save_path}/{experiment_name}_fold_{fold}.pth")

#     # Compute overall averages
#     results['avg_train_loss'] = sum(results['fold_train_loss']) / k_folds
#     results['avg_val_loss'] = sum(results['fold_val_loss']) / k_folds 

#     print(f"\nCross-Validation Complete: Avg Train Loss = {results['avg_train_loss']:.4f}, Avg Val Loss = {results['avg_val_loss']:.4f}")

#     return results

def group_k_fold_training(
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
            val_loss, _, _, _ = evaluate(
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

