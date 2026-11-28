
import torch
from sampling import sample_next_token

logits = torch.tensor([
    5.0, 4.0, 3.0, 2.0, 1.0,
    0.5, 0.2, -1.0, -2.0, -3.0
])

previous_tokens = torch.tensor([0, 1, 3])

next_token = sample_next_token(
    logits=logits,
    previous_tokens=previous_tokens,
    temperature=0.8,
    top_k=5,
    top_p=0.8,
    repetition_penalty=1.5
)

print("Original logits:", logits)
print("Sampled token:", next_token.item())
