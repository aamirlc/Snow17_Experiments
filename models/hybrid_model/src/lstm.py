import torch
from torch import nn


class ParameterLSTM(nn.Module):
    """LSTM that predicts (unconstrained) SNOW-17 parameters for every time step.

    Parameters
    ----------
    input_size : int
        Number of dynamic (meteorological) inputs per time step.
    hidden_size : int
        LSTM hidden size.
    output_size : int
        Number of predicted parameters per time step.
    static_size : int, default 0
        Number of static attributes (e.g. normalized latitude and elevation).
        When > 0, ``forward`` expects ``statics`` of shape ``(batch, static_size)``;
        they are repeated along the time dimension and concatenated to ``x``
        before the LSTM. ``static_size=0`` reproduces the original model.
    """

    def __init__(self, input_size, hidden_size, output_size, static_size=0):
        super().__init__()
        self.input_size = input_size
        self.static_size = static_size
        self.lstm = nn.LSTM(input_size + static_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x, statics=None):
        """x: (batch, seq, input_size); statics: (batch, static_size) or None.

        Returns (batch, seq, output_size).
        """
        if self.static_size > 0:
            if statics is None:
                raise ValueError(f"ParameterLSTM was built with static_size={self.static_size} "
                                 "but no statics were passed to forward().")
            if statics.shape != (x.shape[0], self.static_size):
                raise ValueError(f"statics must have shape (batch, {self.static_size}), "
                                 f"got {tuple(statics.shape)}")
            statics = statics.to(dtype=x.dtype, device=x.device)
            x = torch.cat([x, statics.unsqueeze(1).expand(-1, x.shape[1], -1)], dim=-1)
        elif statics is not None:
            raise ValueError("statics were passed but ParameterLSTM was built with static_size=0.")
        o, (h, c) = self.lstm(x)
        return self.fc(o)
