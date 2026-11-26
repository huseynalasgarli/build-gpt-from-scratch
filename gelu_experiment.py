import torch
import torch.nn as nn

x = torch.tensor([
    -3., -2., -1., -0.5,
     0.,  0.5, 1., 2., 3.
])

gelu = nn.GELU()
relu = nn.ReLU()

print("Input:")
print(x)

print("\nGELU output:")
print(gelu(x))

print("\nReLU output:")
print(relu(x))