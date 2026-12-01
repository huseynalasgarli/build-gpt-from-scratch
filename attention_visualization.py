
import torch
import matplotlib.pyplot as plt

from model import GPT, GPTConfig
from tokenizer import BPETokenizer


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


# -------------------------
# Prepare input
# -------------------------

prompt = "First Citizen:"

tokens = tokenizer.encode(prompt)

x = torch.tensor(
    [tokens],
    dtype=torch.long,
    device=device
)


# -------------------------
# Forward pass
# -------------------------

with torch.no_grad():

    logits, loss, attention_weights = model(
        x,
        return_attention=True
    )


# -------------------------
# Visualize attention
# -------------------------

attention = attention_weights[0][0]

print("Attention shape:", attention.shape)

num_heads = attention.shape[0]

fig, axes = plt.subplots(
    1,
    num_heads,
    figsize=(16, 4)
)

for head in range(num_heads):

    axes[head].imshow(
        attention[head].cpu().numpy(),
        cmap="viridis"
    )

    axes[head].set_title(f"Head {head + 1}")

    axes[head].set_xlabel("Key Position")
    axes[head].set_ylabel("Query Position")

plt.suptitle("Attention Weights")

plt.tight_layout()

plt.savefig("attention_visualization.png")

plt.show()
