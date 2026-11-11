import torch
import torch.nn as nn

# Create an embedding layer
embedding = nn.Embedding(1024, 128)

# Four token IDs
input_ids = torch.tensor([[10, 25, 100, 256]])

# Convert token IDs into vectors
output = embedding(input_ids)

print("Input shape:", input_ids.shape)
print("Output shape:", output.shape)
print("First token embedding:", output[0, 0])