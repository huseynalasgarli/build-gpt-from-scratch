import torch
from model import GPTConfig, GPT

config = GPTConfig()
model = GPT(config)

x = torch.randint(0, config.vocab_size, (32, 128))
y = torch.randint(0, config.vocab_size, (32, 128))

logits, loss = model(x, y)

print("Loss:", loss.item())
print("Logits minimum:", logits.min().item())
print("Logits maximum:", logits.max().item())
print("Logits mean:", logits.mean().item())
print("Logits standard deviation:", logits.std().item())

print("Embedding standard deviation:",
      model.token_embedding.weight.std().item())