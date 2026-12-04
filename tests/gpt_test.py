import torch
from model import GPTConfig, GPT

config = GPTConfig()
model = GPT(config)

input_ids = torch.tensor([[10, 25, 100, 256]])

logits = model(input_ids)

print("Input shape:", input_ids.shape)
print("GPT output shape:", logits.shape)
print("Number of Transformer blocks:", len(model.blocks))
print("Total parameters:", sum(
    p.numel() for p in model.parameters()
))