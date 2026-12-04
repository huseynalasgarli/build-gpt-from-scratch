
import torch
from model import GPT, GPTConfig
from tokenizer import BPETokenizer

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# Load tokenizer
tokenizer = BPETokenizer.load("../tokenizer.json")

# Load validation data
with open("../data/tinyshakespeare.txt", "r", encoding="utf-8") as f:
    text = f.read()

split_index = int(len(text) * 0.9)

val_data = torch.tensor(
    tokenizer.encode(text[split_index:]),
    dtype=torch.long,
    device=device
)

# Load trained model
checkpoint = torch.load(
    "../best_gpt_checkpoint.pth",
    map_location=device,
    weights_only=False
)

config = GPTConfig(**checkpoint["config"])

model = GPT(config).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Model loaded successfully!")
print("Maximum context length:", config.block_size)
print("Validation tokens:", len(val_data))

import torch.nn.functional as F

context_lengths = [16, 32, 64, 128]
batch_size = 128

results = {}

with torch.no_grad():
    for context_length in context_lengths:

        # Create sliding windows of the selected context length
        windows = val_data.unfold(0, context_length, 1)

        start_index = 128 - context_length

        # Remove the final extra window
        windows = windows[start_index:-1]

        targets = val_data[128:]

        total_loss = 0.0
        total_tokens = 0

        for i in range(0, len(windows), batch_size):
            x = windows[i:i + batch_size]
            y = targets[i:i + batch_size]

            logits, _ = model(x)

            # Only use the final position to predict the next token
            last_logits = logits[:, -1, :]

            loss = F.cross_entropy(
                last_logits,
                y,
                reduction="sum"
            )

            total_loss += loss.item()
            total_tokens += y.numel()

        average_loss = total_loss / total_tokens
        perplexity = torch.exp(torch.tensor(average_loss)).item()

        results[context_length] = {
            "loss": average_loss,
            "perplexity": perplexity
        }

        print(f"\nContext length: {context_length}")
        print(f"Validation loss: {average_loss:.4f}")
        print(f"Perplexity: {perplexity:.2f}")