
# hw1-build: caspian-7

import torch

from model import GPT, GPTConfig
from tokenizer import BPETokenizer
from generate import generate


# -------------------------
# Device
# -------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# -------------------------
# Load tokenizer
# -------------------------

tokenizer = BPETokenizer.load("tokenizer.json")


# -------------------------
# Load checkpoint
# -------------------------

checkpoint = torch.load(
    "best_gpt_checkpoint.pth",
    map_location=device,
    weights_only=False
)

config = GPTConfig()

model = GPT(config).to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Checkpoint step:", checkpoint["step"])
print("Validation loss:", checkpoint["best_val_loss"])


# -------------------------
# Prepare prompt
# -------------------------

prompt = "First Citizen:"

prompt_ids = tokenizer.encode(prompt)


# -------------------------
# Top-K experiment
# -------------------------

top_k_values = [None, 5, 10, 50]

for k in top_k_values:

    print("\n" + "=" * 60)
    print("Top-K:", k)
    print("=" * 60)

    output = generate(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=100,
        temperature=1.0,
        top_k=k,
        top_p=None,
        use_cache=True,
        seed=42
    )

    generated_text = tokenizer.decode(output)

    print(generated_text)
