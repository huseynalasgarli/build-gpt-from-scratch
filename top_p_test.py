import torch
import torch.nn.functional as F

from sampling import apply_top_p

logits = torch.tensor([
    2.0, 1.5, 1.0, 0.5, 0.1
])

top_p = 0.8

filtered_logits = apply_top_p(
    logits,
    top_p
)

probabilities = F.softmax(
    filtered_logits,
    dim=-1
)

print("Original logits:")
print(logits)

print("\nFiltered logits:")
print(filtered_logits)

print("\nProbabilities:")
print(probabilities)

print("\nNon-zero candidates:")
print((probabilities > 0).sum().item())