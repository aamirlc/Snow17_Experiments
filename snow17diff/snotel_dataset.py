import os
import torch
import numpy as np
import pandas as pd
import xarray as xr
from torch.utils.data import Dataset

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def load_forcing(path):
    """Load forcing data from zarr file."""
    ds = xr.open_zarr(path)
    df = ds.to_dataframe()
    df = df.dropna() #FIXME gapfill that jawn
    df.WTEQ = df.WTEQ * 1000
    df.PRCPSA = df.PRCPSA * 1000
    return df

def reshape_data(x, y, seq_length, date_array, in_org, wteq, stride=5, pred_length=15):

    num_samples, num_features = x.shape

    x_new = np.zeros(((num_samples - seq_length) // stride + 1, seq_length, num_features))
    y_new = np.zeros(((num_samples - seq_length) // stride + 1, pred_length))  
    dates_new = np.zeros(((num_samples - seq_length) // stride + 1, seq_length, 1))  
    in_org_new = np.zeros(((num_samples - seq_length) // stride + 1, seq_length, 2))  
    wteq_new = np.zeros(((num_samples - seq_length) // stride + 1, pred_length))  

    for i, idx in enumerate(range(0, num_samples - seq_length - pred_length, stride)):
        x_new[i, :, :] = x[idx:idx + seq_length, :]
        dates_new[i, :] = date_array[idx:idx + seq_length, :]
        in_org_new[i, :] = in_org[idx:idx + seq_length, :]
        
        y_slice = y[idx + seq_length:idx + seq_length + pred_length, 0]  # Grab 30 days for loss calculation
        wteq_slice = wteq[idx + seq_length:idx + seq_length + pred_length, 0]  # Grab 30 days for loss calculation

        if len(y_slice) < pred_length:
            y_new[i, :len(y_slice)] = y_slice
            wteq_new[i, :len(wteq_slice)] = wteq_slice
        else:
            y_new[i, :] = y_slice
            wteq_new[i, :] = wteq_slice

    return x_new, y_new, dates_new, in_org_new, wteq_new

# def reshape_data(x, y, seq_length, date_array, in_org, wteq):
#     """
#     Reshaping matrix data into sample shape for LSTM training.
#     """
#     num_samples, num_features = x.shape

#     x_new = np.zeros((num_samples - seq_length + 1, seq_length, num_features))
#     y_new = np.zeros((num_samples - seq_length + 1, 1)) 
#     dates_new = np.zeros((num_samples - seq_length + 1, seq_length, 1)) # figure out a better way to do this
#     in_org_new = np.zeros((num_samples - seq_length + 1, seq_length, 2)) # figure out a better way to do this
#     wteq_new = np.zeros((num_samples - seq_length + 1, 1)) 

#     for i in range(0, x_new.shape[0]):
#         x_new[i, :, :num_features] = x[i:i + seq_length, :]
#         dates_new[i, :] = date_array[i:i + seq_length, :]
#         in_org_new[i, :] = in_org[i:i + seq_length, :]
#         y_slice = y[i + seq_length - 1, 0]
#         wteq_slice = wteq[i + seq_length - 1, 0]
#         y_new[i, :] = y_slice
#         wteq_new[i, :] = wteq_slice

#     return x_new, y_new, dates_new, in_org_new, wteq_new

class SnotelDataset(Dataset):
    """Snotel dataset for training LSTM model."""
    def __init__(self, basins, path='../data', seq_length=365, period='train', stride=5, pred_length=15,
                 train_ratio=0.7, val_ratio=0.15,
                 dates=None, means=None, stds=None, metadata=None):
    
        """
        Initialize the dataset.

        :param basins: List of basin IDs.
        :param seq_length: Sequence length for LSTM input.
        :param period: One of 'train', 'val', or 'test' for selecting dataset.
        :param train_ratio: Ratio of data to use for training.
        :param val_ratio: Ratio of data to use for validation.
        """

        self.basins = basins
        self.path = path
        self.seq_length = seq_length
        self.period = period
        self.dates = dates
        self.stride = stride
        self.pred_length = pred_length

        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.means = means
        self.stds = stds

        self.metadata = metadata

        # load data into memory

        self.x, self.y, self.station_ids, self.date_array, self.in_org, self.wteq, self.statics = self._load_and_split_data() 

        # number of samples in dataset

        self.n_samples = self.x.shape[0]

    def __len__(self):
        return self.n_samples
        
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx], self.station_ids[idx], self.date_array[idx], self.in_org[idx], self.wteq[idx], self.statics[idx]
        
    def _load_and_split_data(self):

        """Load data for :param basin."""

        all_x, all_y, all_station_ids, all_date_array, all_in_org, all_wteq, all_statics = [], [], [], [], [], [], []

        for station_id, basin in enumerate(self.basins):
            # Load data for each basin
            file_path = os.path.join(f'{self.path}/{basin}.zarr') # TODO MANAGE THE PATHS
            df = load_forcing(file_path)

            if self.metadata and basin in self.metadata:
                latitude = self.metadata[basin]['latitude']
                elevation = self.metadata[basin]['elevation']
            else:
                raise ValueError(f"Metadata for basin {basin} is missing!")

            static_features = np.array([latitude, elevation])

            # Compute train, val, test sizes
            total_len = len(df)
            train_len = int(total_len * self.train_ratio)
            val_len = int(total_len * self.val_ratio)
            test_len = total_len - train_len - val_len

            # Split data
            if self.period == 'train':
                df_split = df.iloc[:train_len]
                if self.means is None or self.stds is None:
                    self.means = df_split.mean()
                    self.stds = df_split.std()
            elif self.period == 'val':
                df_split = df.iloc[train_len:train_len + val_len]
                if self.means is None or self.stds is None:
                    self.means = df_split.mean()
                    self.stds = df_split.std()
            elif self.period == 'test':
                df_split = df.iloc[train_len + val_len:]
                if self.means is None or self.stds is None:
                    self.means = df_split.mean()
                    self.stds = df_split.std()
            else:
                raise ValueError("Invalid period specified. Use 'train', 'val', or 'test'.")

            # Reshape data for LSTM
            x_split, y_split, date_array_split, in_org_split, wteq_split = reshape_data(
                self._normalize(
                    np.array([df_split.PRCPSA.values, df_split.TMAX.values, df_split.TMIN.values, df_split.TAVG.values]).T,
                    'input',
                ),
                self._normalize(np.array([df_split.WTEQ.values]).T, 'output'),
                self.seq_length, 
                np.array([df_split.index.values]).T,
                np.array([df_split.PRCPSA.values, df_split.TAVG.values]).T,
                np.array([df_split.WTEQ.values]).T, self.stride,
                self.pred_length
            )

            # Station IDs
            station_ids_split = np.full((x_split.shape[0],), station_id)

            static_split = np.tile(static_features, (x_split.shape[0], 1))

            # Append data
            all_x.append(x_split)
            all_y.append(y_split)
            all_station_ids.append(station_ids_split)
            all_date_array.append(date_array_split)
            all_in_org.append(in_org_split)
            all_wteq.append(wteq_split)
            all_statics.append(static_split)

        # Combining data from all basins
        x_all = np.concatenate(all_x, axis=0)
        y_all = np.concatenate(all_y, axis=0)
        station_ids_all = np.concatenate(all_station_ids, axis=0)
        date_array_all = np.concatenate(all_date_array, axis=0)
        in_org_all = np.concatenate(all_in_org, axis=0)
        wteq_all = np.concatenate(all_wteq, axis=0)
        statics_all = np.concatenate(all_statics, axis=0)

        return (
            torch.from_numpy(x_all).float(), 
            torch.from_numpy(y_all).float(), 
            torch.from_numpy(station_ids_all).long(), 
            torch.from_numpy(date_array_all).float(), 
            torch.from_numpy(in_org_all).float(), 
            torch.from_numpy(wteq_all).float(), 
            torch.from_numpy(statics_all).float()
        )
    
    def _normalize(self, feature, variable):
        """Normalize the data using the means and stds."""
        if variable == 'input':
            means = np.array([self.means.PRCPSA, self.means.TMAX, self.means.TMIN, self.means.TAVG])
            stds = np.array([self.stds.PRCPSA, self.stds.TMAX, self.stds.TMIN, self.stds.TAVG])
            feature = (feature - means) / stds
        elif variable == 'output':
            mean = self.means.WTEQ
            std = self.stds.WTEQ
            feature = (feature - mean) / std
        else:
            raise ValueError('variable must be input or output')
        
        return feature
    
    def _rescale(self, feature, variable):
        """Rescale the data using the means and stds."""
        if variable == 'input':
            means = np.array([self.means.PRCPSA, self.means.TMAX, self.means.TMIN, self.means.TAVG])
            stds = np.array([self.stds.PRCPSA, self.stds.TMAX, self.stds.TMIN, self.stds.TAVG])
            feature = feature * stds + means
        elif variable == 'output':
            mean = self.means.WTEQ
            std = self.stds.WTEQ
            feature = feature * std + mean
        else:
            raise ValueError('variable must be input or output')
        
        return feature
        
    def get_means(self):
        """Return the means of the input features."""
        return self.means
        
    def get_stds(self):
        """Return the stds of the input features."""
        return self.stds