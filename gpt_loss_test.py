import torch
from model import GPTConfig, GPT

config = GPTConfig()
model = GPT(config)

# Random training batch
x = torch.randint(0, config.vocab_size, (32, 128))
y = torch.randint(0, config.vocab_size, (32, 128))

# Forward pass with targets
logits, loss = model(x, y)

print("Logits shape:", logits.shape)
print("Loss:", loss.item())

# Forward pass without targets
logits, loss = model(x)

print("Inference logits shape:", logits.shape)
print("Inference loss:", loss)
