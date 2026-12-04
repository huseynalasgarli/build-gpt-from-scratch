import torch
import torch.nn as nn

# Create input
x = torch.randn(1, 4, requires_grad=True)

# Create a simple transformation
linear = nn.Linear(4, 4, bias=False)

# Forward pass
transformed = linear(x)

# Residual connection
output = x + transformed

# Calculate a simple loss
loss = output.sum()

# Backpropagation
loss.backward()

print("Input:", x)
print("Transformed:", transformed)
print("Output:", output)
print("Input gradient:", x.grad)