import torch
from model import GPTConfig, TransformerBlock, GPT

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

config = GPTConfig()

block = TransformerBlock(config).to(device)

# Batch size = 2
# Sequence length = 5
# Embedding dimension = 128

x = torch.randn(2, 5, 128, device=device)

# Forward pass
output, present_kv = block(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("KV cache:", present_kv)

block.eval()

with torch.no_grad():

    output, present_kv = block(
        x,
        use_cache=True
    )

print("\nWith KV cache:")
print("Output shape:", output.shape)

print("Key shape:", present_kv[0].shape)
print("Value shape:", present_kv[1].shape)

config = GPTConfig()
model = GPT(config)

model.eval()

idx = torch.randint(
    0, config.vocab_size,
    (2, 5),
    device=device
)

with torch.no_grad():
    logits = model(idx)

print("Input shape:", idx.shape)
print("Logits shape:", logits.shape)