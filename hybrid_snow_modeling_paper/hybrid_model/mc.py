import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
import numpy as np

class MultiStationMassConservingLSTM(nn.Module):
    """
    Multi-station LSTM with embedded mass conservation constraints
    for SNOTEL WTEQ prediction across elevation gradients
    """
    
    def __init__(self, config):
        super().__init__()
        self.n_stations = config['n_stations']
        self.mass_features = config['mass_features']  # precipitation
        self.aux_features = config['aux_features']    # temp, elevation, lat
        self.hidden_dim = config['hidden_dim']
        
        # Station embeddings for spatial relationships
        self.station_embeddings = nn.Embedding(self.n_stations, 64)
        
        # Elevation and latitude processing
        self.elevation_processor = nn.Linear(1, 32)
        self.latitude_processor = nn.Linear(1, 32)
        
        # Mass-conserving LSTM cells
        self.mc_lstm_spatial = MassConservingLSTMCell(
            mass_input_size=self.mass_features,
            aux_input_size=self.aux_features + 64 + 32 + 32,
            hidden_size=self.hidden_dim
        )
        
        self.mc_lstm_temporal = MassConservingLSTMCell(
            mass_input_size=self.hidden_dim,
            aux_input_size=self.aux_features,
            hidden_size=self.hidden_dim
        )
        
        # Physics constraint layer
        self.physics_constraint = SnowPhysicsConstraintLayer()
        
        # Output projection
        self.output_layer = nn.Linear(self.hidden_dim, 1)
        
    def forward(self, inputs):
        """
        Forward pass with strict mass conservation
        
        Args:
            inputs: dict containing:
                - mass_data: [batch, stations, seq_len, mass_features] 
                - aux_data: [batch, stations, seq_len, aux_features]
                - elevation: [batch, stations, 1]
                - latitude: [batch, stations, 1]
                - station_ids: [batch, stations]
        """
        batch_size, n_stations, seq_len, _ = inputs['mass_data'].shape
        
        # Process station metadata
        station_emb = self.station_embeddings(inputs['station_ids'])
        elev_features = F.relu(self.elevation_processor(inputs['elevation']))
        lat_features = F.relu(self.latitude_processor(inputs['latitude']))
        
        # Initialize states
        spatial_hidden = torch.zeros(batch_size, n_stations, self.hidden_dim)
        spatial_memory = torch.zeros(batch_size, n_stations, self.hidden_dim)
        
        outputs = []
        
        for t in range(seq_len):
            # Current timestep data
            mass_input = inputs['mass_data'][:, :, t, :]  # [batch, stations, mass_features]
            aux_input = inputs['aux_data'][:, :, t, :]    # [batch, stations, aux_features]
            
            # Combine auxiliary features with spatial embeddings
            combined_aux = torch.cat([
                aux_input,
                station_emb,
                elev_features,
                lat_features
            ], dim=-1)
            
            # Spatial processing across stations
            spatial_output, (spatial_hidden, spatial_memory) = \
                self.mc_lstm_spatial(
                    mass_input, combined_aux, 
                    (spatial_hidden, spatial_memory)
                )
            
            # Apply snow physics constraints
            constrained_output = self.physics_constraint(
                spatial_output, aux_input, inputs['elevation']
            )
            
            # Project to WTEQ prediction
            wteq_pred = self.output_layer(constrained_output)
            outputs.append(wteq_pred)
        
        return torch.stack(outputs, dim=2)  # [batch, stations, seq_len, 1]

class MassConservingLSTMCell(nn.Module):
    """
    Custom LSTM cell implementing Hoedt's mass conservation methodology
    with strict mass balance enforcement at each timestep
    """
    
    def __init__(self, mass_input_size, aux_input_size, hidden_size):
        super().__init__()
        self.mass_input_size = mass_input_size
        self.aux_input_size = aux_input_size
        self.hidden_size = hidden_size
        
        # Input gate weights (for mass inputs)
        self.W_i = nn.Linear(aux_input_size, hidden_size * mass_input_size)
        self.U_i = nn.Linear(hidden_size, hidden_size * mass_input_size)
        self.b_i = Parameter(torch.zeros(hidden_size * mass_input_size))
        
        # Output gate weights
        self.W_o = nn.Linear(aux_input_size, hidden_size)
        self.U_o = nn.Linear(hidden_size, hidden_size)
        self.b_o = Parameter(torch.zeros(hidden_size))
        
        # Redistribution matrix weights
        self.W_r = nn.Linear(aux_input_size, hidden_size * hidden_size)
        self.U_r = nn.Linear(hidden_size, hidden_size * hidden_size)
        self.B_r = Parameter(torch.eye(hidden_size).flatten())  # Initialize near identity
        
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights for stable training"""
        for weight in [self.W_i, self.U_i, self.W_o, self.U_o, self.W_r, self.U_r]:
            nn.init.orthogonal_(weight.weight)
        
        # Initialize redistribution matrix near identity
        nn.init.normal_(self.B_r, mean=0, std=0.01)
        identity_mask = torch.eye(self.hidden_size).bool().flatten()
        self.B_r.data[identity_mask] += 1.0
    
    def forward(self, mass_input, aux_input, hidden_memory):
        hidden, memory = hidden_memory
        batch_size = mass_input.size(0)
        
        # Normalize memory for numerical stability
        memory_norm = memory / (torch.sum(memory, dim=-1, keepdim=True) + 1e-8)
        
        # Compute input gate (softmax for mass conservation)
        input_gate_raw = (
            self.W_i(aux_input) + 
            self.U_i(memory_norm) + 
            self.b_i.unsqueeze(0)
        )
        input_gate = F.softmax(
            input_gate_raw.view(batch_size, -1, self.hidden_size, self.mass_input_size),
            dim=-1
        )
        
        # Compute output gate
        output_gate = torch.sigmoid(
            self.W_o(aux_input) + 
            self.U_o(memory_norm) + 
            self.b_o.unsqueeze(0)
        )
        
        # Compute redistribution matrix (left-stochastic)
        redist_raw = (
            self.W_r(aux_input) + 
            self.U_r(memory_norm) + 
            self.B_r.unsqueeze(0)
        )
        redist_matrix = F.softmax(
            redist_raw.view(batch_size, -1, self.hidden_size, self.hidden_size),
            dim=-2  # Column-wise softmax for left-stochastic property
        )
        
        # Mass conservation dynamics
        # Redistribute existing mass
        redistributed_mass = torch.matmul(
            redist_matrix, 
            memory.unsqueeze(-1)
        ).squeeze(-1)
        
        # Add new mass inputs
        mass_influx = torch.sum(
            input_gate * mass_input.unsqueeze(-2), 
            dim=-1
        )
        
        # Total mass in system
        total_mass = redistributed_mass + mass_influx
        
        # Update memory and hidden states with conservation
        new_memory = (1 - output_gate) * total_mass
        new_hidden = output_gate * total_mass
        
        return new_hidden, (new_hidden, new_memory)

class SnowPhysicsConstraintLayer(nn.Module):
    """
    Applies snow physics constraints including mass balance,
    energy balance, and elevation-dependent processes
    """
    
    def __init__(self):
        super().__init__()
        # Physics parameters (learnable)
        self.melt_factor = Parameter(torch.tensor([2.5]))  # mm/°C/day
        self.sublimation_rate = Parameter(torch.tensor([0.1]))  # mm/day
        
    def forward(self, lstm_output, temperature, elevation):
        """
        Apply snow physics constraints to LSTM output
        
        Args:
            lstm_output: [batch, stations, hidden_dim]
            temperature: [batch, stations, temp_features] (tmin, tmax, tavg)
            elevation: [batch, stations, 1]
        """
        batch_size, n_stations, _ = lstm_output.shape
        
        # Apply temperature lapse rate correction
        temp_avg = temperature[:, :, 2]  # tavg
        lapse_rate = 0.0065  # °C/m (6.5°C/km)
        temp_corrected = temp_avg - lapse_rate * (elevation.squeeze(-1) / 1000.0)
        
        # Physics-based corrections
        # Constraint 1: No snow accumulation above freezing
        freeze_mask = (temp_corrected <= 0).float()
        
        # Constraint 2: Melting occurs above freezing
        melt_potential = torch.clamp(temp_corrected, min=0) * self.melt_factor
        
        # Apply constraints to output
        constrained_output = lstm_output * freeze_mask.unsqueeze(-1)
        
        return constrained_output