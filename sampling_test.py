
import torch
import torch.nn.functional as F

from generate import (
    sample_next_token,
    apply_top_k,
    apply_top_p
)

logits = torch.tensor([2.0, 1.5, 1.0, 0.5, 0.1])

# Test greedy sampling
print("Greedy:", sample_next_token(logits, 0))

# Test temperature sampling
torch.manual_seed(42)
print("Temperature:", sample_next_token(logits, 1.0))

# Test top-k
top_k_logits = apply_top_k(logits, 3)

print("Top-k logits:", top_k_logits)
print("Top-k probabilities:", F.softmax(top_k_logits, dim=-1))

# Test top-p
top_p_logits = apply_top_p(logits, 0.8)

print("Top-p logits:", top_p_logits)
print("Top-p probabilities:", F.softmax(top_p_logits, dim=-1))

# Test edge cases
print("Top-k larger than vocabulary:",
      apply_top_k(logits, 100))

print("Top-p = 1:",
      apply_top_p(logits, 1.0))
