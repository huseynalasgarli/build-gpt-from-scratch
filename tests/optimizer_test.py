import torch
from model import GPTConfig, GPT

config = GPTConfig()
model = GPT(config)

# Create optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4,
    weight_decay=0.1
)

# Dummy training batch
x = torch.randint(0, config.vocab_size, (32, 128))
y = torch.randint(0, config.vocab_size, (32, 128))

# Forward pass
logits, loss = model(x, y)

print("Initial loss:", loss.item())

# Clear old gradients
optimizer.zero_grad(set_to_none=True)

# Calculate gradients
loss.backward()

# Update parameters
optimizer.step()

print("Training step completed!")

# Check updated loss
logits, new_loss = model(x, y)

print("Loss after one update:", new_loss.item())