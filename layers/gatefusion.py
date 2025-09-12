import torch
import torch.nn as nn
import torch.nn.functional as F

class GateFusion(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.gate_linear = nn.Linear(2 * d_model, d_model)
        self.sigmoid = nn.Sigmoid()

        nn.init.xavier_uniform_(self.gate_linear.weight)
        nn.init.constant_(self.gate_linear.bias, 0.1)

    def forward(self, x_attn, x_conv):

        combined = torch.cat([x_attn, x_conv], dim=-1)  # (B, T, 2*d_model)
        gate = self.sigmoid(self.gate_linear(combined))  # (B, T, d_model)


        # fused = gate * x_attn + (1 - gate) * x_conv  # (B, T, d_model)
        fused = gate * x_attn + (1 - gate) * x_conv 


        return fused
