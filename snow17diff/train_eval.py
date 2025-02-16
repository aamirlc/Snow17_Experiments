import numpy as np
from tqdm import tqdm

import torch
from torch import nn
from torch.nn import functional as F

from utils import get_julian_day


def train(model, 
          optimizer, 
          dataloader, 
          snow_model, 
          parameter_limits, 
          pred_length=15,
          lambda_penalty=0.1,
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

        all_params = torch.stack([uadj, mfmax, mfmin, tipm, nmf, plwhc, pxtemp1, pxtemp2], dim=-1)

        param_change = (all_params[:, 1:, :] - all_params[:, :-1, :]) / (all_params[:, :-1, :] + 1e-5) # to avoid division by zero
        penalty_mask = (param_change > 0.2).float() 
        penalty = torch.sum(penalty_mask * param_change) * lambda_penalty

        y_pred = snow_model(jday, oi[:, :, 0], oi[:, :, -1], latitude, elevation, 24, 1.0, uadj, 1.0,
                                 mfmax, mfmin, tipm, nmf, plwhc, pxtemp1, pxtemp2).to(device) 
        
        # add a penalty if the parameters exceed previous day's values by 20% or more

        loss = F.mse_loss(oo, y_pred[:, -pred_length:]) + (penalty).to(device) # 30 days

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
             device='cuda'):
    
    """Validation of an epoch."""

    model.eval()
    criterion = nn.MSELoss()
    loss_avg = 0.0

    obs, preds = [], [] 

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

            pbar.update(1)
            pbar.set_postfix(loss=loss.item())

    obs = np.concatenate(obs, axis=0)
    preds = np.concatenate(preds, axis=0)
    
    return loss_avg / len(dataloader), obs, preds


def train_and_evaluate(model, 
                       optimizer, 
                       train_loader, 
                       val_loader, 
                       snow_model, 
                       lim, 
                       save_path='../experiment_states', 
                       experiment_name='dummy_name', 
                       num_epochs=10, 
                       device='cuda'):
    
    """Training and evaluation loop."""

    history = {'train_loss': [], 'val_loss': []}
    best_val_loss = float('inf')  # initialize loss to infinity
    best_model_path = f"{save_path}/{experiment_name}.pth"

    for epoch in range(num_epochs):
        # Training and eval

        train_loss = train(model, optimizer, train_loader, snow_model, lim)
        val_loss, _, _ = evaluate(model, optimizer, val_loader, snow_model, lim)

        # Store losses
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        # saving the best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)  
            print(f"Best model saved at epoch {epoch + 1} with Val Loss: {val_loss:.4f}")

        print(f"Epoch {epoch + 1}/{num_epochs}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")

    return history
