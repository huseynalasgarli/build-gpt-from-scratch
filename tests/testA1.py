import torch
from model import GPT, GPTConfig

config = GPTConfig(
    use_position_embedding=False
)

model = GPT(config)

idx = torch.randint(0, config.vocab_size, (2, 10))

logits, loss = model(idx)

print("Position embedding:", model.position_embedding)
print("Logits shape:", logits.shape)