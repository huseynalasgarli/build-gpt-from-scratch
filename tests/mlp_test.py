import torch
import torch.nn as nn

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd, bias=False),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd, bias=False),
            nn.Dropout(config.dropout)
        )

    def forward(self, x):
        return self.network(x)


# Test
from model import GPTConfig

config = GPTConfig()
mlp = MLP(config)

x = torch.randn(1, 4, 128)

output = mlp(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
