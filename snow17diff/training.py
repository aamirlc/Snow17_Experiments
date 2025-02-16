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
from train_eval import train, evaluate, train_and_evaluate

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

STATION_METADATA = {} 
for _, row in stations.iterrows():
    STATION_METADATA[row['paths']] = {
        'elevation': row['elevation'],
        'latitude': row['latitude']
    }

# Hyperparameters and dataloading

train_basins = stations['paths'].to_list()

# filter train basins to only include those existing in the folder with the data

train_basins = [basin for basin in train_basins if os.path.exists(f'../data/{basin}.zarr')]

# count the number of basins with 'AK' in the name, and exclude ALASKA basins

train_basins = [basin for basin in train_basins if 'AK' not in basin]

idx = 0 #TODO do better
basins = [basin for basin in train_basins[idx:idx+200]] #TODO do better

sequence_length = 365
batch_size = 1024
hidden_size = 64
epochs = 20
learning_rate = 0.001

ds_train = SnotelDataset(basins=basins, 
                         seq_length=sequence_length, 
                         period='train', # train and val ratios are 0.7, 0.15
                         stride=5, pred_length=15,  
                         metadata=STATION_METADATA)
train_loader = DataLoader(ds_train, 
                          batch_size=batch_size, 
                          num_workers=10, 
                          pin_memory=True, 
                          shuffle=True)

ds_val = SnotelDataset(basins=basins, 
                       seq_length=sequence_length, 
                       period='val',
                       means=ds_train.get_means(), 
                       stds=ds_train.get_stds(), 
                       pred_length=15,
                       stride=5,
                       metadata=STATION_METADATA)
val_loader = DataLoader(ds_val, 
                        batch_size=2048, 
                        num_workers=10, 
                        pin_memory=True, 
                        shuffle=False)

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

losses = train_and_evaluate(model, 
                            optimizer, 
                            train_loader, 
                            val_loader, 
                            snow_17, 
                            limits, 
                            experiment_name=f'basins_{idx}_to_{idx+200}_b{batch_size}_h{hidden_size}_lr{learning_rate}_reg{20}', 
                            num_epochs=epochs, 
                            device=device)