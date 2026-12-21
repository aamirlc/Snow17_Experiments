import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xarray as xr

import torch
from torch.optim import Adam
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.snotel_dataset import SnotelDataset
from src.diff_snow17 import SNOW17Diff
from src.lstm import ParameterLSTM
from utils import get_julian_day, param_scaler # rn the param scaler is not used, but it will be used in the future
from hybrid_train_eval_spatial import initialize_optimizer
from hybrid_train_eval_spatial import randomized_cluster_spatial_holdout, test_cluster_from_csv

# Device configuration

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Feed normalized latitude/elevation to the LSTM (ParameterLSTM static_size=2).
# SNOW-17 always receives each sample's own raw latitude/elevation.
USE_STATICS = True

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

stations = pd.read_csv('./csv_spare/snotel_locations.csv')
selected_sites = pd.read_csv('./csv_spare/clusters.csv') 


STATION_METADATA = {} 
for _, row in stations.iterrows():
    STATION_METADATA[row['paths']] = {
        'elevation': row['elevation'],
        'latitude': row['latitude']
    }

# Hyperparameters and dataloading

cluster_csv_path = '../randomized_cluster_experiments_v0/random_cluster_cv_random_grouping_for_spatial_holdouts_2_20250919_075546/random_cluster_assignments.csv'
cluster_df = pd.read_csv(cluster_csv_path)
cluster_df = cluster_df.rename(columns={'random_cluster': 'cluster'})

test_cluster_id = 3

train_basins = cluster_df[cluster_df['cluster'] != test_cluster_id]['site_id'].tolist()

valid_basins = []

for basin in train_basins:
    # Check if file exists
    if not os.path.exists(f'../data/snotel_raw/{basin}.zarr'):
        print(f"Excluding {basin}: file not found")
        continue
    
    # Exclude Alaska
    if 'AK' in basin:
        print(f"Excluding {basin}: Alaska site")
        continue
    
    # Check sufficient data (>7 years)
    try:
        data_basin = xr.open_zarr(f'../data/snotel_raw/{basin}.zarr').to_dataframe()
        data_basin = data_basin.dropna()
        if data_basin['PRCPSA'].shape[0] > 365 * 7:
            valid_basins.append(basin)
        else:
            print(f"Excluding {basin}: insufficient data ({data_basin['PRCPSA'].shape[0]} days)")
    except Exception as e:
        print(f"Excluding {basin}: error loading data - {e}")

train_basins = valid_basins
print(f"\nTotal basins for training (excluding test cluster {test_cluster_id}): {len(train_basins)}")

# Hyperparameters
sequence_length = 365
batch_size = 1024
hidden_size = 64
learning_rate = 0.001


valid_basins = []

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

sequence_length = 365
batch_size = 1024
hidden_size = 64
epochs = 20
learning_rate = 0.001

''' training conditions for the model are
   - sequence length of 365 days
   - hidden size of 64
   - train_ratio of 1.0
   - val_ratio of 0.0
   - stride of 5
   - pred_length of 15 days
''' 

ds_train = SnotelDataset(basins=train_basins, 
                         seq_length=sequence_length, 
                         period='train',
                         stride=5, 
                         pred_length=15,
                         train_ratio=0.7,  
                         metadata=STATION_METADATA)

# Snow model setup
# components of the hybrid model 

model = ParameterLSTM(input_size=ds_train.x.shape[-1], 
                      hidden_size=hidden_size, 
                      output_size=8,
                      static_size=2 if USE_STATICS else 0).to(device) # outputs 8 parameters

# natively batched over samples; lat/elev are per-sample tensors
snow_17 = SNOW17Diff() # the snow model outputs the snow water equivalent

optimizer = Adam(model.parameters(), lr=learning_rate) 

# training 


# Run 
#results = randomized_cluster_spatial_holdout(
#    model_class=ParameterLSTM,
#    dataset_class=SnotelDataset,  
#    cluster_assignments=cluster_df,  
#    snow_model=snow_17,  
#    epochs=50,
#    optimizer_fn=initialize_optimizer,
#    batch_size=1024,
#    save_path="../randomized_spatial_holdout_v2",
#    device="cuda:7",
#    limits=limits, 
#    model_args={
#        'input_size': ds_train.x.shape[-1], 
#        'hidden_size': 64, 
#        'output_size': 8
#    },
#    experiment_name="hybrid_spatial_holdout",
#    pred_length=15,
#    STATION_METADATA=STATION_METADATA,
#    use_statics=USE_STATICS
#)

results = test_cluster_from_csv(
    model_class=ParameterLSTM,
    dataset_class=SnotelDataset,
    cluster_csv_path=cluster_csv_path,
    test_cluster=test_cluster_id,
    snow_model=snow_17,
    epochs=15,
    optimizer_fn=initialize_optimizer,
    batch_size=256,
    save_path=f"../test_cluster_holdout{test_cluster_id}",
    device="cuda:0",
    limits=limits,
    model_args={
        'input_size': ds_train.x.shape[-1], 
        'hidden_size': 64, 
        'output_size': 8
    },
    experiment_name="hybrid_cluster_test",
    pred_length=15,
    early_stopping_patience=5,
    min_delta=1e-6,
    STATION_METADATA=STATION_METADATA,
    use_statics=USE_STATICS
)

print(f"Test results for cluster {test_cluster_id}:")
print(results)
