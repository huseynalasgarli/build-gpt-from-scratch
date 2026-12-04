import torch
import torch.nn as nn

# Configuration
vocab_size = 1024
block_size = 128
n_embd = 128

# Create embedding layers
token_embedding = nn.Embedding(vocab_size, n_embd)
position_embedding = nn.Embedding(block_size, n_embd)

# Four input tokens
input_ids = torch.tensor([[10, 25, 100, 256]])

# Get token embeddings
token_vectors = token_embedding(input_ids)

# Create position IDs: [0, 1, 2, 3]
positions = torch.arange(input_ids.shape[1])

# Get positional embeddings
position_vectors = position_embedding(positions)

# Add both embeddings
output = token_vectors + position_vectors

print("Token embeddings:", token_vectors.shape)
print("Position embeddings:", position_vectors.shape)
print("Final output:", output.shape)