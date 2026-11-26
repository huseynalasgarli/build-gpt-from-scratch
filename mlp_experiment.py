import torch
import torch.nn as nn


class ManualMLP(nn.Module):
    def __init__(self, n_embd):
        super().__init__()

        self.fc1 = nn.Linear(n_embd, 4 * n_embd, bias=False)
        self.activation = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(4 * n_embd, n_embd, bias=False)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        x = self.dropout(x)

        return x


# Test the MLP
n_embd = 128
mlp = ManualMLP(n_embd)

x = torch.randn(2, 5, n_embd)
output = mlp(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)

print("First linear layer:", mlp.fc1)
print("Second linear layer:", mlp.fc2)