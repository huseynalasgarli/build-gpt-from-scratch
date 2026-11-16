import torch

# Three token representations
Q = torch.tensor([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0]
])

K = torch.tensor([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0]
])

# Calculate similarity scores
scores = Q @ K.T

print("Attention scores:")
print(scores)

# Scale scores
scores = scores / (2 ** 0.5)

# Convert scores into probabilities
attention_weights = torch.softmax(scores, dim=-1)

print("Attention weights:")
print(attention_weights)