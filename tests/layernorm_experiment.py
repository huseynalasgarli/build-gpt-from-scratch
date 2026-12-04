import torch
import torch.nn as nn

# Create sample input
x = torch.tensor([
    [10.0, 20.0, 30.0, 40.0],
    [100.0, 200.0, 300.0, 400.0]
])

print("Original input:")
print(x)

layer_norm = nn.LayerNorm(4)

normalized = layer_norm(x)

print("\nNormalized output:")
print(normalized)

print("\nMean of each row:")
print(normalized.mean(dim=-1))

print("\nVariance of each row:")
print(normalized.var(dim=-1, unbiased=False))