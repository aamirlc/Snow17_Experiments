import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from torch.optim import Adam
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from sklearn.model_selection import KFold
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

from snotel_dataset import SnotelDataset
from diff_snow17 import SNOW17Diff
from lstm import ParameterLSTM
from utils import get_julian_day, param_scaler # rn the param scaler is not used, but it will be used in the future
from train_eval import train, evaluate, train_and_evaluate, group_k_fold_training, initialize_optimizer

# Device configuration

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Param limits

limits = {
    'uadj': (0, 0.3),
    'mfmax': (0, 3.0),
    'mfmin': (-1.0, 0.5),
    'tipm': (0.1, 1.0),
    'nmf': (0, 0.7),
    'plwhc': (0, 0.5),
    'pxtemp1': (-3, 0),
    'pxtemp2': (0, 3),
}

# Metadata

stations = pd.read_csv('snotel_locations.csv')
selected_sites = pd.read_csv('../selected_sites.csv')


STATION_METADATA = {} 
for _, row in stations.iterrows():
    STATION_METADATA[row['paths']] = {
        'elevation': row['elevation'],
        'latitude': row['latitude']
    }

# Hyperparameters and dataloading

train_basins = selected_sites['site_id'].to_list()

# filter train basins to only include those existing in the folder with the data

train_basins = [basin for basin in train_basins if os.path.exists(f'../data/{basin}.zarr')]

# count the number of basins with 'AK' in the name, and exclude ALASKA basins

train_basins = [basin for basin in train_basins if 'AK' not in basin]

sequence_length = 365
batch_size = 1024
hidden_size = 64
epochs = 20
learning_rate = 0.001

''' training conditions for the model are
   - sequence length of 365 days
   - batch size of 1024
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
                         train_ratio=1.0,  
                         metadata=STATION_METADATA)

# Snow model setup
# components of the hybrid model 

model = ParameterLSTM(input_size=ds_train.x.shape[-1], 
                      hidden_size=hidden_size, 
                      output_size=8).to('cuda') # outputs 8 parameters

snow_component = SNOW17Diff().forward
snow_17 = torch.vmap(snow_component, 
                     in_dims=(0, 0, 0, None, None, None, None, 0, None, 0, 0, 0, 0, 0, 0, 0)) # the snow model outputs the snow water equivalent

optimizer = Adam(model.parameters(), lr=learning_rate) 

# training 

# losses = train_and_evaluate(model, 
#                             optimizer, 
#                             train_loader,  
#                             snow_17, 
#                             limits, 
#                             experiment_name=f'b{batch_size}_h{hidden_size}_lr{learning_rate}_reg{10}', 
#                             num_epochs=epochs, 
#                             val_loader=val_loader,
#                             device=device)

# results = group_k_fold_training(
#     ParameterLSTM,
#     ds_train, 
#     snow_17,
#     epochs=10,
#     optimizer_fn=initialize_optimizer,
#     k_folds=10,
#     batch_size=1024,
#     save_path="../experiment_states",
#     device="cuda",
#     model_args={'input_size': ds_train.x.shape[-1], 
#                 'hidden_size': 64, 
#                 'output_size': 8},
#     experiment_name='experiment_1',
#     limits=limits,
# )


results = group_k_fold_training(
    model_class=ParameterLSTM,
    dataset=ds_train, 
    snow_model=snow_17,
    epochs=10,
    optimizer_fn=initialize_optimizer,
    k_folds=5, 
    batch_size=1024,
    save_path="../experiment_states_refined",
    device="cuda",
    model_args={'input_size': ds_train.x.shape[-1], 
                'hidden_size': 64, 
                'output_size': 8},
    experiment_name='experiment_1',
    limits=limits,
    pred_length=15  # Make sure to pass your prediction length
)