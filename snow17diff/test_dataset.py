"""PyTorch Dataset for testing the hybrid model."""

import torch
from torch.utils.data import Dataset

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

