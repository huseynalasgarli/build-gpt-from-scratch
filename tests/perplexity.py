import torch
import math

from model import GPTConfig, GPT
from tokenizer import BPETokenizer

def calculate_perplexity(loss):
    return math.exp(loss)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

checkpoint = torch.load(
    "../best_gpt_checkpoint.pth",
    map_location=device,
    weights_only=False
)

config = GPTConfig(**checkpoint["config"])

model = GPT(config).to(device)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

validation_loss = checkpoint["best_val_loss"]

perplexity = calculate_perplexity(validation_loss)

print("Validation loss:", validation_loss)
print("Perplexity:", perplexity)