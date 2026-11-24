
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


# Initialize model
config = GPTConfig()

model = GPT(config).to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# Prepare prompt
prompt = "First Citizen:"
prompt_ids = tokenizer.encode(prompt)


experiments = [
    {"top_k": None, "top_p": None},
    {"top_k": 10, "top_p": None},
    {"top_k": None, "top_p": 0.8},
    {"top_k": 10, "top_p": 0.8},
]

for experiment in experiments:

    print("\n" + "=" * 60)
    print(experiment)
    print("=" * 60)

    output = generate(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=100,
        temperature=1.0,
        top_k=experiment["top_k"],
        top_p=experiment["top_p"],
        use_cache=True,
        seed=42
    )

    print(tokenizer.decode(output))
