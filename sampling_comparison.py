import torch
import torch.nn.functional as F

from sampling import apply_top_k, apply_top_p

logits = torch.tensor([3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0])

# Configuration 1: Temperature only
temperature = 0.7
temperature_logits = logits / temperature
temperature_probs = F.softmax(temperature_logits, dim=-1)

# Configuration 2: Top-K
top_k_logits = apply_top_k(logits, top_k=3)
top_k_probs = F.softmax(top_k_logits, dim=-1)

# Configuration 3: Top-P
top_p_logits = apply_top_p(logits, top_p=0.8)
top_p_probs = F.softmax(top_p_logits, dim=-1)

print("Temperature only:")
print(temperature_probs)

print("\nTop-K:")
print(top_k_probs)

print("\nTop-P:")
print(top_p_probs)


# Combined sampling

temperature = 0.7

combined_logits = logits / temperature

combined_logits = apply_top_k(
    combined_logits,
    top_k=5
)

combined_logits = apply_top_p(
    combined_logits,
    top_p=0.8
)

combined_probs = F.softmax(
    combined_logits,
    dim=-1
)

print("\nCombined sampling:")
print(combined_probs)

print(
    "Non-zero candidates:",
    (combined_probs > 0).sum().item()
)