# hw1-build: caspian-7

import torch

from model import GPT, GPTConfig
from tokenizer import BPETokenizer
from generate import generate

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

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


print("Using device:", device)
print("Model parameters:", sum(
    p.numel() for p in model.parameters()
))
print("Context window:", model.config.block_size)

# Encode prompt
prompt = "First Citizen:"
prompt_ids = tokenizer.encode(prompt)

# Generate text
output_ids = generate(
    model=model,
    prompt_ids=prompt_ids,
    max_new_tokens=100,
    temperature=0.8,
    top_k=50,
    top_p=0.9,
    use_cache=True,
    seed=42
)

# Decode
generated_text = tokenizer.decode(output_ids)

print("Generated text:")
print(generated_text)

print("\nGenerated tokens:", len(output_ids) - len(prompt_ids))
output_ids_2 = generate(
    model=model,
    prompt_ids=prompt_ids,
    max_new_tokens=100,
    temperature=0.8,
    top_k=50,
    top_p=0.9,
    use_cache=True,
    seed=42
)

print(
    "Reproducible:",
    output_ids == output_ids_2
)

# Test cached generation
cached = generate(
    model,
    prompt_ids,
    max_new_tokens=30,
    temperature=0,
    use_cache=True
)

# Test non-cached generation
uncached = generate(
    model,
    prompt_ids,
    max_new_tokens=30,
    temperature=0,
    use_cache=False
)

print("Cached:", cached)
print("Uncached:", uncached)
print("Identical:", cached == uncached)