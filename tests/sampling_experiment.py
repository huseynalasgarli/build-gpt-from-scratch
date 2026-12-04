import torch
import torch.nn.functional as F

# Example logits
logits = torch.tensor([
    2.0, 1.5, 1.0, 0.5, 0.1
])

# Convert logits into probabilities
probabilities = F.softmax(logits, dim=-1)

print("Probabilities:")
print(probabilities)

# Greedy decoding
greedy_token = torch.argmax(probabilities)

print("\nGreedy token:")
print(greedy_token.item())

# Random sampling
sampled_token = torch.multinomial(
    probabilities,
    num_samples=1
)

print("\nSampled token:")
print(sampled_token.item())

temperatures = [0.5, 1.0, 2.0]

for temperature in temperatures:

    scaled_logits = logits / temperature

    probabilities = F.softmax(
        scaled_logits,
        dim=-1
    )

    print(f"\nTemperature: {temperature}")
    print(probabilities)