import torch
from torch.utils.data import Dataset

import xarray as xr

from kfold_dset import TemporalRegionalDataset
from torch.utils.data import DataLoader

import os

from src.lstm import ParameterLSTM 
from src.diff_snow17 import SNOW17Diff 

import torch
import numpy as np
import pandas as pd
from torch.optim import Adam


from src.snotel_dataset import SnotelDataset
from src.lstm import ParameterLSTM  
from src.diff_snow17 import SNOW17Diff  
from utils import get_julian_day
from kfold_temporal import temporal_regional_training

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

stations = pd.read_csv('snotel_locations.csv')
selected_sites = pd.read_csv('clusters.csv')

def initialize_optimizer(model):
    return Adam(model.parameters(), lr=0.001)


STATION_METADATA = {} 
for _, row in stations.iterrows():
    STATION_METADATA[row['paths']] = {
        'elevation': row['elevation'],
        'latitude': row['latitude']
    }

print(STATION_METADATA['301_CA_SNTL'])

train_basins = selected_sites['site_id'].to_list()

basins_to_exclude = pd.read_csv('train_basins.csv')['basin'].to_list()

# filter train basins to only include those existing in the folder with the data

train_basins = [basin for basin in train_basins if os.path.exists(f'../data/snotel_raw/{basin}.zarr')]
train_basins = [basin for basin in train_basins if basin not in basins_to_exclude]

# count the number of basins with 'AK' in the name, and exclude ALASKA basins

train_basins = [basin for basin in train_basins if 'AK' not in basin]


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

ds_train = TemporalRegionalDataset(
    basins=train_basins,
    seq_length=365,
    period='train',
    stride=5,  
    pred_length=15,
)

model = ParameterLSTM(input_size=ds_train.x.shape[-1], 
                      hidden_size=64, 
                      output_size=8).to('cuda') # outputs 8 parameters

snow_component = SNOW17Diff().forward
snow_17 = torch.vmap(snow_component, 
                     in_dims=(0, 0, 0, None, None, None, 0, 0, None, 0, 0, 0, None, 0, 0, 0)) # the snow model outputs the snow water equivalent

optimizer = Adam(model.parameters(), lr=0.001) 

# 8. Run the temporal training
results, results_dir = temporal_regional_training(
    model_class=ParameterLSTM,
    dataset=ds_train,
    snow_model=snow_17,
    epochs=15,
    optimizer_fn=initialize_optimizer,
    batch_size=2048,
    save_path="./temporal_experiments",
    device="cuda:0",
    limits=limits,
    model_args={
        'input_size': ds_train.x.shape[-1],  
        'hidden_size': 64,                   
        'output_size': 8                   
    },
    experiment_name="snow_temporal_kfold",
    pred_length=15
)

print(f"Temporal training completed! Results saved to: {results_dir}")

import pandas as pd
summary = pd.read_csv(f"{results_dir}/experiment_summary.csv")
print(f"Average test loss: {summary['test_loss'].mean():.6f}")
print(f"Best site: {summary.loc[summary['test_loss'].idxmin(), 'site_id']}")
print(f"Worst site: {summary.loc[summary['test_loss'].idxmax(), 'site_id']}")