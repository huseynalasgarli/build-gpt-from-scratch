import torch
from model import GPTConfig, TransformerBlock

config = GPTConfig()

block = TransformerBlock(config)

x = torch.randn(1, 4, 128)

output = block(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("Number of parameters:", sum(
    p.numel() for p in block.parameters()
))