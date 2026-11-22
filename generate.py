# hw1-build: caspian-7

import torch
from model import GPTConfig, GPT
from tokenizer import BPETokenizer

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load tokenizer
tokenizer = BPETokenizer.load("tokenizer.json")

# Load checkpoint
checkpoint = torch.load(
    "best_gpt_checkpoint.pth",
    map_location=device,
    weights_only=False
)

# Initialize model
config = GPTConfig()
model = GPT(config).to(device)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("Checkpoint step:", checkpoint["step"])
print("Validation loss:", checkpoint["best_val_loss"])

# Text generation
@torch.no_grad()
def generate(model, idx, max_new_tokens):

    for _ in range(max_new_tokens):

        # Keep only the last block_size tokens
        idx_cond = idx[:, -config.block_size:]

        # Forward pass
        logits, loss = model(idx_cond)

        # Get predictions for the last position
        logits = logits[:, -1, :]

        # Convert logits into probabilities
        probabilities = torch.softmax(logits, dim=-1)

        # Sample next token
        next_token = torch.multinomial(
            probabilities, num_samples=1
        )

        # Append new token
        idx = torch.cat((idx, next_token), dim=1)

    return idx

# Starting prompt
prompt = "First Citizen:"

input_tokens = tokenizer.encode(prompt)

idx = torch.tensor(
    [input_tokens],
    dtype=torch.long,
    device=device
)

# Generate
output = generate(
    model,
    idx,
    max_new_tokens=300
)

# Decode
generated_text = tokenizer.decode(
    output[0].tolist()
)

print("\nGenerated text:\n")
print(generated_text)
