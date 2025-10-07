"""Simple LSTM model for predicting Snotel snow water equivalent (SWE) values."""

import torch
import torch.nn as nn
from torch.nn import functional as F

class Model(nn.Module):
    """Implementation of a single layer LSTM network"""
    
    def __init__(self, input_size, hidden_size, output_size):
        super(Model, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        o, (h, c) = self.lstm(x)
        o = F.tanh(o)
        return self.fc(o)[:, -1, :]
    
# def count_parameters(model):
#     return sum(p.numel() for p in model.parameters() if p.requires_grad)

# input_size = 4
# hidden_size = 64
# output_size = 1
# model = Model(input_size, hidden_size, output_size)
# print(f"Number of trainable parameters: {count_parameters(model)}")