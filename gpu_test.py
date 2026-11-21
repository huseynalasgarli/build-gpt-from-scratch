import torch
from model import GPTConfig, GPT

# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# Create model
config = GPTConfig()
model = GPT(config).to(device)

# Create batch directly on GPU
x = torch.randint(
    0, config.vocab_size, (32, 128), device=device
)

y = torch.randint(
    0, config.vocab_size, (32, 128), device=device
)

# Forward pass
logits, loss = model(x, y)

# Backward pass
loss.backward()

print("Model device:", next(model.parameters()).device)
print("Input device:", x.device)
print("Logits shape:", logits.shape)
print("Loss:", loss.item())
print("GPU name:", torch.cuda.get_device_name(0))
