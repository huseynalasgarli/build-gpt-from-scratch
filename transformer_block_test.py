import torch
from model import GPTConfig, TransformerBlock

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

config = GPTConfig()

block = TransformerBlock(config).to(device)

# Batch size = 2
# Sequence length = 5
# Embedding dimension = 128

x = torch.randn(2, 5, 128, device=device)

# Forward pass
output, present_kv = block(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("KV cache:", present_kv)