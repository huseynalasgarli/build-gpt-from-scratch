import torch
from model import GPTConfig, GPT

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# Configuration
config = GPTConfig()

print("\nGPT Configuration:")
print(config)

# Initialize model
model = GPT(config).to(device)

# Load checkpoint
checkpoint = torch.load(
    "best_gpt_checkpoint.pth",
    map_location=device,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("\nModel loaded successfully!")

# Create random input
idx = torch.randint(
    0,
    config.vocab_size,
    (2, 5),
    device=device
)

# Forward pass
with torch.no_grad():
    logits, loss = model(idx)

print("\nInput shape:", idx.shape)
print("Logits shape:", logits.shape)

# Inspect predictions for the last position
last_logits = logits[:, -1, :]

print("\nLast position logits shape:")
print(last_logits.shape)

# Convert logits into probabilities
probabilities = torch.softmax(
    last_logits,
    dim=-1
)

print("\nProbabilities shape:")
print(probabilities.shape)

print("\nProbability sum:")
print(probabilities[0].sum().item())

# Find most likely next token
predicted_token = torch.argmax(
    probabilities,
    dim=-1
)

print("\nPredicted token IDs:")
print(predicted_token)