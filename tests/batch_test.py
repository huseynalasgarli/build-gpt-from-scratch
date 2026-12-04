import torch

tokens = torch.tensor([10, 25, 100, 256, 300])

x = tokens[:-1]
y = tokens[1:]

print("Input:", x)
print("Target:", y)