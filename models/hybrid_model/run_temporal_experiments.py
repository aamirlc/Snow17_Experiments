# run_temporal_experiment.py

import os
import pandas as pd
import numpy as np
import torch
import xarray as xr
from src.diff_snow17 import SNOW17Diff
from src.lstm import ParameterLSTM
from hybrid_train_eval_spatial import train, evaluate  # these are common for every experiment 
from hybrid_train_eval_temporal import TemporalRegionalDataset, train_regional_model

device = "cuda:7"

# Feed normalized latitude/elevation to the LSTM (ParameterLSTM static_size=2).
# SNOW-17 always receives each sample's own raw latitude/elevation.
USE_STATICS = True

# Parameter limits
param_limits = {
    'scf': (0.7, 1.6),
    'uadj': (0.05, 0.2),
    'mfmax': (0.6, 2.5),
    'mfmin': (0.05, 0.59),
    'tipm': (0.1, 1.0),
    'plwhc': (0, 0.4),
    'pxtemp1': (-3, 0),
    'pxtemp2': (0, 3),
}

# Load metadata
stations = pd.read_csv('snotel_locations.csv')
STATION_METADATA = {
    row['paths']: {
        'elevation': row['elevation'],
        'latitude': row['latitude']
    }
    for _, row in stations.iterrows()
}

# Load and filter sites
selected_sites = pd.read_csv('metrics_temporal_regional.csv')
all_sites = selected_sites['basins'].tolist()

# Filter: exists, not Alaska (there are a lot of site in the metadata file that I downloaded that are not in the data directory)
all_sites = [s for s in all_sites 
             if os.path.exists(f'../data/snotel_raw/{s}.zarr') 
             and 'AK' not in s]

# Filter: sufficient data (at least 7 years)
valid_basins = []
for basin in all_sites:
    try:
        data = xr.open_zarr(f'../data/snotel_raw/{basin}.zarr').to_dataframe().dropna()
        if len(data) > 365 * 7:
            valid_basins.append(basin)
    except:
        continue

print(f"Using {len(valid_basins)} valid basins")

valid_basins = valid_basins[3:]

np.random.seed(442)
np.random.shuffle(valid_basins)

# Initialize snow model (natively batched over samples; lat/elev are per-sample tensors)
snow_17 = SNOW17Diff()

RUN_NUMBER = 5  # this is just for seed calculation and experiment naming
SEED = 42 + (RUN_NUMBER - 1) * 100
GPU_ID = 7  

SAVE_PATH = "../regional_results"
os.makedirs(SAVE_PATH, exist_ok=True)

print(f"\n{'*'*80}")
print(f"STARTING RUN {RUN_NUMBER}")
print(f"Seed: {SEED}, GPU: cuda:{GPU_ID}")
print(f"{'*'*80}\n")

# Train
result = train_regional_model(
    model_class=ParameterLSTM,
    all_sites=valid_basins,
    metadata=STATION_METADATA,
    snow_model=snow_17,
    param_limits=param_limits,
    epochs=15,
    data_path='../data',
    temporal_split=(0.7, 0.15, 0.15),
    batch_size=256,
    learning_rate=0.001,
    model_args={'input_size': 4, 'hidden_size': 64, 'output_size': 8},
    save_path=SAVE_PATH,
    experiment_name=f"final_run{RUN_NUMBER:02d}",
    pred_length=15,
    patience=5,
    device=f"cuda:{GPU_ID}",
    seed=SEED,
    train_fn=train,
    eval_fn=evaluate,
    use_statics=USE_STATICS
)

print(f"\n{'*'*80}")
print(f"RUN {RUN_NUMBER} COMPLETE!")
print(f"Test Loss: {result['test_loss']:.6f}")
print(f"Best Epoch: {result['best_epoch']}")
print(f"{'*'*80}\n")