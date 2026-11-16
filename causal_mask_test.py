import torch

scores = torch.tensor([
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
    [1.0, 1.0, 2.0]
])

# Create a lower triangular mask
mask = torch.tril(torch.ones(3, 3))

# Block future positions
masked_scores = scores.masked_fill(mask == 0, float("-inf"))

# Apply softmax
attention_weights = torch.softmax(masked_scores, dim=-1)

print("Causal mask:")
print(mask)

print("Masked scores:")
print(masked_scores)

print("Attention weights:")
print(attention_weights)