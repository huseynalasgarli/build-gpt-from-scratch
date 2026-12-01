
# hw1-build: caspian-7

import torch

from model import GPT, GPTConfig
from tokenizer import BPETokenizer
from generate import generate


# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# Load tokenizer
tokenizer = BPETokenizer.load("tokenizer.json")


# Load checkpoint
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


# Prepare prompt
prompt = "First Citizen:"

prompt_ids = tokenizer.encode(prompt)


# Top-P experiment
top_p_values = [0.5, 0.7, 0.9, 0.95, 1.0]

for p in top_p_values:

    print("\n" + "=" * 60)
    print("Top-P:", p)
    print("=" * 60)

    output = generate(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=100,
        temperature=1.0,
        top_k=None,
        top_p=p,
        use_cache=True,
        seed=42
    )

    generated_text = tokenizer.decode(output)

    print(generated_text)
