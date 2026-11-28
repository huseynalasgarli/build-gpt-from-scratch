
import torch
from sampling import apply_repetition_penalty

logits = torch.tensor([4.0, 2.0, -2.0, 3.0, 1.0])

# Tokens 0, 2 and 3 have appeared before
previous_tokens = torch.tensor([0, 2, 3, 0])

penalty = 2.0

modified_logits = apply_repetition_penalty(
    logits,
    previous_tokens,
    penalty
)

print("Original logits:")
print(logits)

print("\nModified logits:")
print(modified_logits)

print("\nOriginal logits unchanged:")
print(logits)
