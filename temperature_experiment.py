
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

# Starting prompt
prompt = "First Citizen:"
prompt_ids = tokenizer.encode(prompt)

# Temperature experiments
temperatures = [0.0, 0.5, 1.0, 1.5]

for temperature in temperatures:

    print("\n" + "=" * 60)
    print("Temperature:", temperature)
    print("=" * 60)

    output = generate(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=100,
        temperature=temperature,
        use_cache=True,
        seed=42
    )

    generated_text = tokenizer.decode(output)

    print(generated_text)
