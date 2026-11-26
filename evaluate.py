
import torch
import torch.nn.functional as F

from model import GPT, GPTConfig
from tokenizer import BPETokenizer


device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)

# Load tokenizer
tokenizer = BPETokenizer.load("tokenizer.json")

print("Vocabulary size:", len(tokenizer.vocab))# Model configuration

config = GPTConfig(
    vocab_size=len(tokenizer.vocab),
    block_size=128,
    n_layer=4,
    n_head=4,
    n_embd=128,
    dropout=0.1
)

print(config)

# Load checkpoint
checkpoint = torch.load(
    "best_gpt_checkpoint.pth",
    map_location=device,
    weights_only=False
)

print("Checkpoint step:", checkpoint["step"])
print("Best validation loss:", checkpoint["best_val_loss"])

model = GPT(config).to(device)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("Model loaded successfully!")

# Load dataset
with open("data/tinyshakespeare.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Split dataset (90% training, 10% holdout)
split_index = int(len(text) * 0.9)

train_text = text[:split_index]
val_text = text[split_index:]

# Encode holdout text
val_data = torch.tensor(
    tokenizer.encode(val_text),
    dtype=torch.long,
    device=device
)

print("Total characters:", len(text))
print("Training characters:", len(train_text))
print("Holdout characters:", len(val_text))
print("Holdout tokens:", len(val_data))


import math

@torch.no_grad()
def evaluate_full(model, data):
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    for start in range(0, len(data) - config.block_size, 128):

        x = data[start:start + config.block_size]
        y = data[start + 1:start + config.block_size + 1]

        x = x.unsqueeze(0)
        y = y.unsqueeze(0)

        _, loss = model(x, y)

        total_loss += loss.item() * config.block_size
        total_tokens += config.block_size

    average_loss = total_loss / total_tokens

    return average_loss

full_loss = evaluate_full(model, val_data)

full_perplexity = math.exp(full_loss)

print("Full holdout loss:", full_loss)
print("Full holdout perplexity:", full_perplexity)