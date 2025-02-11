# Testing the saved model state

import os
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from utils import get_julian_day, compute_metrics, param_scaler
from snotel_dataset import SnotelDataset
from diff_snow17 import SNOW17Diff
from train_eval import evaluate

from lstm import ParameterLSTM




limits = {
    'uadj': (0, 0.3),
    'mfmax': (0, 2.0),
    'mfmin': (0, 0.5),
    'tipm': (0.1, 1.0),
    'nmf': (0, 0.7),
    'plwhc': (0, 0.5),
    'pxtemp1': (-2, 0),
    'pxtemp2': (0, 2),
}

# Metadata

stations = pd.read_csv('snotel_locations.csv')

STATION_METADATA = {} 
for _, row in stations.iterrows():
    STATION_METADATA[row['paths']] = {
        'elevation': row['elevation'],
        'latitude': row['latitude']
    }

# Hyperparameters and dataloading

test_basins = stations['paths'].to_list()

# filter train basins to only include those existing in the folder with the data

test_basins = [basin for basin in test_basins if os.path.exists(f'../data/{basin}.zarr')]

# count the number of basins with 'AK' in the name, and exclude ALASKA basins

test_basins = [basin for basin in test_basins if 'AK' not in basin]

idx = 105 #TODO do better
basins_used_in_training = [basin for basin in test_basins[idx:idx+100]] #TODO do better
basins_for_testing = [basin for basin in test_basins[205:305]]

sequence_length = 365
batch_size = 1024
hidden_size = 64
epochs = 60
device = 'cuda'

ds_train = SnotelDataset(basins=basins_used_in_training,
                          seq_length=sequence_length,
                          period='train',
                          metadata=STATION_METADATA)


# load the best model state from the experiment_states folder

model = ParameterLSTM(input_size=ds_train[0][0].shape[-1], 
                      hidden_size=hidden_size, 
                      output_size=8).to(device)

model.load_state_dict(torch.load('basins_105_to_205_1024_64_0.001.pth'))
model.eval()

snow_component = SNOW17Diff().forward
snow_17 = torch.vmap(snow_component, 
                     in_dims=(0, 0, 0, None, None, None, None, 0, None, 0, 0, 0, 0, 0, 0, 0)) # the snow model outputs the snow water equivalent
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

obs_arr, preds_arr = [], []

nses = []
metrics_df = pd.DataFrame()

for basin in basins_for_testing:
    print(f"Testing station {basin}")  

    ds_test = SnotelDataset(
        basins=[basin], seq_length=365, period='train',
        means=ds_train.means, stds=ds_train.stds,
        train_ratio=1.0, val_ratio=0.0, 
        metadata=STATION_METADATA
    ) 

    test_loader = DataLoader(ds_test, batch_size=2048, shuffle=False)

    val_loss, obs, preds = evaluate(model, optimizer, test_loader, snow_17, limits)
    metrics = compute_metrics(obs, preds)

    obs_arr.append(obs)
    preds_arr.append(preds)

    print(f"Metrics for station {basin}: {metrics}")

    # save the nse metrics for each station
    nses.append(metrics['NSE'])

metrics_df['basins'] = [basins for basins in basins_for_testing]
metrics_df['nse'] = nses    

metrics_df.to_csv('metrics_second_run.csv')