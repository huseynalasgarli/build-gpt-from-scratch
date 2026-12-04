import torch
from model import GPT, GPTConfig

config = GPTConfig()
model = GPT(config)
model.eval()

input_ids = torch.tensor([[10, 25, 100, 256]])

with torch.no_grad():
    # Process all tokens at once
    full_logits, _ = model(input_ids)

    # Process tokens one at a time using KV cache
    past_kvs = None
    incremental_logits = []

    for i in range(input_ids.size(1)):
        token = input_ids[:, i:i+1]

        logits, _, past_kvs = model(
            token,
            past_kvs=past_kvs,
            use_cache=True
        )

        incremental_logits.append(logits)

    incremental_logits = torch.cat(incremental_logits, dim=1)

print("Full vs incremental:",
      torch.allclose(full_logits, incremental_logits, atol=1e-5))

print("Full logits shape:", full_logits.shape)
print("Incremental logits shape:", incremental_logits.shape)