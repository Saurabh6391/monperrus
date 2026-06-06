import torch
import torch.nn as nn

class ActivationReconstructor(nn.Module):

    def __init__(self, projection_dim=768, hidden_dim=2048):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(projection_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, hidden_dim)
        )

    def forward(self, x):
        return self.network(x)