import torch
import matplotlib.pyplot as plt

from model import GPTConfig, GPT
from tokenizer import BPETokenizer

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

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Model loaded successfully!")

# Prepare prompt
prompt = (
    "First Citizen: Before we proceed, "
    "tell me what you think about the king."
)

tokens = tokenizer.encode(prompt)

idx = torch.tensor(
    [tokens],
    dtype=torch.long,
    device=device
)

# Request attention weights
with torch.no_grad():
    logits, loss, attention_weights = model(
        idx,
        return_attention=True
    )

print("\nLogits shape:", logits.shape)
print("Number of attention layers:", len(attention_weights))

# Inspect every layer
for i, weights in enumerate(attention_weights):
    print(f"\nLayer {i + 1}")
    print("Attention shape:", weights.shape)
    print("Attention sum:", weights[0, 0, -1].sum().item())
    print("Attention weights for last token:", weights[0, 0, -1])

# Decode token IDs into readable labels
token_labels = [
    repr(tokenizer.decode([token_id]))
    for token_id in tokens
]

# Convert attention weights into NumPy arrays
# Shape per layer: [4 heads, sequence, sequence]
fig, axes = plt.subplots(
    4, 4,
    figsize=(18, 16),
    layout="constrained"
)

for layer_index in range(4):

    attention = (
        attention_weights[layer_index][0]
        .detach()
        .cpu()
        .numpy()
    )

    for head_index in range(4):

        ax = axes[layer_index, head_index]

        matrix = attention[head_index]

        image = ax.imshow(
            matrix,
            cmap="viridis",
            vmin=0,
            vmax=1
        )

        ax.set_title(
            f"Layer {layer_index + 1} - Head {head_index + 1}"
        )

        ax.set_xticks(range(len(token_labels)))
        ax.set_yticks(range(len(token_labels)))

        ax.set_xticklabels(
            token_labels,
            rotation=60,
            ha="right",
            fontsize=7
        )

        ax.set_yticklabels(
            token_labels,
            fontsize=7
        )

        ax.set_xlabel("Key tokens")
        ax.set_ylabel("Query tokens")

fig.colorbar(
    image,
    ax=axes.ravel().tolist(),
    label="Attention weight",
    shrink=0.8
)

plt.suptitle(
    "Attention Patterns - All 4 Layers",
    fontsize=18
)

plt.savefig(
    "all_attention_heads.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()