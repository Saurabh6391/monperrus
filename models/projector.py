import torch.nn as nn

class ActivationProjector(nn.Module):

    def __init__(self, input_dim=2048, projection_dim=768):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, projection_dim)
        )

    def forward(self, x):
        return self.network(x)