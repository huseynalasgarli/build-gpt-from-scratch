import torch
import torch.nn as nn

# Three predictions, each with four possible classes
logits = torch.tensor([
    [2.0, 1.0, 0.5, 0.1],
    [0.1, 2.0, 0.5, 1.0],
    [0.5, 0.2, 2.0, 0.1]
])

# Correct answers
targets = torch.tensor([0, 1, 2])

# Cross-entropy loss
loss_function = nn.CrossEntropyLoss()

loss = loss_function(logits, targets)

print("Logits shape:", logits.shape)
print("Targets shape:", targets.shape)
print("Cross-entropy loss:", loss.item())
