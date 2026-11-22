
import torch
from model import GPT, GPTConfig

# Initialize model
config = GPTConfig()
model = GPT(config)

model.eval()

# Test input
idx = torch.tensor([[10, 25, 100, 256, 300]])

# -------------------------
# Normal forward pass
# -------------------------

with torch.no_grad():
    normal_logits, _ = model(idx)

# -------------------------
# Cached forward pass
# -------------------------

with torch.no_grad():

    # First 4 tokens
    first_logits, _, cache = model(
        idx[:, :4],
        use_cache=True
    )

    # Last token using previous cache
    cached_logits, _, updated_cache = model(
        idx[:, 4:],
        past_kvs=cache,
        use_cache=True
    )

# -------------------------
# Compare results
# -------------------------

normal_last = normal_logits[:, -1, :]

difference = torch.max(
    torch.abs(normal_last - cached_logits[:, -1, :])
)

print("Normal logits shape:", normal_logits.shape)
print("Cached logits shape:", cached_logits.shape)

print("Number of cached layers:", len(updated_cache))

print("Maximum difference:", difference.item())

print(
    "KV cache correct:",
    torch.allclose(
        normal_last,
        cached_logits[:, -1, :],
        atol=1e-5
    )
)

# Check cache dimensions
for i, (k, v) in enumerate(updated_cache):
    print(f"Layer {i + 1} K shape:", k.shape)
    print(f"Layer {i + 1} V shape:", v.shape)
