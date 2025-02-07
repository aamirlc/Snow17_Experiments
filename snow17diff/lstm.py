import torch
from torch import nn

class ParameterLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        o, (h, c) = self.lstm(x)
        return self.fc(o) # shape is (batch, sequence_length, output_size) 