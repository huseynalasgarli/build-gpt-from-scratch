import torch
from model import GPTConfig, CausalSelfAttentionK

config = GPTConfig()

attention = CausalSelfAttentionK(config)

# One batch, four tokens, 128 dimensions
x = torch.randn(1, 4, 128)

output, _ = attention(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("Number of attention heads:", attention.n_head)
print("Dimension per head:", attention.head_dim)
