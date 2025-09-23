#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import pandas as pd
import xarray as xr
import numpy as np

import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# In[2]:


os.chdir('..')


# In[3]:


os.getcwd()


# In[4]:


from utils import compute_metrics


# In[5]:


predictions_path = 'temporal_regional_results/predictions/'


# In[6]:


metrics_df = pd.read_csv('temporal_regional_results/temporal_regional_metrics.csv')
metrics_df['kgess'] = (metrics_df.kge + 0.41) / 1.41


# In[7]:


metrics_df.head()


# In[8]:


for files in os.listdir(predictions_path):
    df = pd.read_csv(predictions_path + files)
    df = df[pd.to_datetime(df['dates']).dt.year > 1970]
    df['dates'] = pd.to_datetime(df['dates']).dt.round('D')


    df.to_csv(predictions_path + files, index=False)


# In[9]:


# snow metrics for each snow year in the test set

# peak swe magnitude (each year), peak swe timing error (each year), average melt time from peak swe to 0 (each year),  

def compute_swe_magnitude(df):
    """
    Compute the error in the peak SWE magnitude.
    """


# In[10]:


sample_df = pd.read_csv(predictions_path + '301_CA_SNTL_predictions.csv')

sample_df['dates'] = pd.to_datetime(sample_df['dates'])
sample_df = sample_df.set_index('dates')
years = np.unique((sample_df.index - pd.DateOffset(months=9)).year)
maxes = []

for y in years:
    start = pd.Timestamp(year=y, month=10, day=1)
    end = pd.Timestamp(year=y+1, month=9, day=30)
    period = sample_df.loc[(sample_df.index >= start) & (sample_df.index <= end)]
    if not period.empty:
        max_obs = period['observations'].max()
        max_pred = period['predictions'].max()
        maxes.append({'water_year': y+1, 'max_obs': max_obs, 'max_pred': max_pred})
maxes_df = pd.DataFrame(maxes)

errors = []
error_percentages = []

for years in maxes_df.water_year:
    errors.append(maxes_df.loc[maxes_df.water_year == years, 'max_pred'].values[0] - maxes_df.loc[maxes_df.water_year == years, 'max_obs'].values[0])
    error_percentages.append((maxes_df.loc[maxes_df.water_year == years, 'max_pred'].values[0] - maxes_df.loc[maxes_df.water_year == years, 'max_obs'].values[0]) / ((maxes_df.loc[maxes_df.water_year == years, 'max_obs'].values[0]) + 0.001) * 100)
    


# In[11]:


# peak swe timing error (each year)

sample_df = pd.read_csv(predictions_path + '301_CA_SNTL_predictions.csv')

sample_df['dates'] = pd.to_datetime(sample_df['dates'])
sample_df = sample_df.set_index('dates')
years = np.unique((sample_df.index - pd.DateOffset(months=9)).year)
maxes = []

for y in years:
    start = pd.Timestamp(year=y, month=10, day=1)
    end = pd.Timestamp(year=y+1, month=9, day=30)
    period = sample_df.loc[(sample_df.index >= start) & (sample_df.index <= end)]
    if not period.empty:
        peak_obs = period['observations'].idxmax()
        peak_pred = period['predictions'].idxmax()
        timing_error = (peak_pred - peak_obs).days
        print(f"Year: {y+1}, Peak Timing Error: {timing_error} days")


# In[12]:


# error in the average melt time from peak SWE to 0 (each year)

sample_df = pd.read_csv(predictions_path + '301_CA_SNTL_predictions.csv')
sample_df['dates'] = pd.to_datetime(sample_df['dates'])
sample_df = sample_df.set_index('dates')
years = np.unique((sample_df.index - pd.DateOffset(months=9)).year)
melt_times = []

for y in years:
    start = pd.Timestamp(year=y, month=10, day=1)
    end = pd.Timestamp(year=y+1, month=9, day=30)
    period = sample_df.loc[(sample_df.index >= start) & (sample_df.index <= end)]
    if not period.empty:
        peak_obs = period['observations'].idxmax()
        peak_pred = period['predictions'].idxmax()
        obs_melt_time = (period.loc[peak_obs:]['observations'] == 0).idxmax() - peak_obs
        pred_melt_time = (period.loc[peak_pred:]['predictions'] == 0).idxmax() - peak_pred
        melt_time_error = (pred_melt_time - obs_melt_time).days
        melt_times.append({'water_year': y+1, 'melt_time_error': melt_time_error})
melt_times_df = pd.DataFrame(melt_times)
melt_times_df['melt_time_error'] = melt_times_df['melt_time_error'].astype(int)
melt_times_df


# In[37]:


# components of the kge

obs, preds = sample_df['observations'], sample_df['predictions']

obs_mean = sample_df['observations'].mean()
pred_mean = sample_df['predictions'].mean()

obs_std = np.std(obs, ddof=1)  # Sample standard deviation
pred_std = np.std(preds, ddof=1)  # Sample standard deviation

correlation = np.corrcoef(obs, preds)[0, 1]

bias_ratio = pred_mean / obs_mean if obs_mean != 0 else np.nan

cv_pred = pred_std / pred_mean if pred_mean != 0 else np.nan
cv_obs = obs_std / obs_mean if obs_mean != 0 else np.nan
variability_ratio = cv_pred / cv_obs if cv_obs != 0 else np.nan

kge = 1 - np.sqrt((correlation - 1) ** 2 + (bias_ratio - 1) ** 2 + (variability_ratio - 1) ** 2)

print(kge)


# In[39]:


compute_metrics(obs, preds)


# In[ ]:




