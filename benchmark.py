import time
import torch

from model import GPT, GPTConfig
from tokenizer import BPETokenizer
from generate import generate

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

tokenizer = BPETokenizer.load("tokenizer.json")

checkpoint = torch.load(
    "best_gpt_checkpoint.pth",
    map_location=device,
    weights_only=False
)

config = GPTConfig()
model = GPT(config).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

prompt = "First Citizen:"
prompt_ids = tokenizer.encode(prompt)

max_new_tokens = 120

# -------------------------
# Benchmark without KV cache
# -------------------------

if device.type == "cuda":
    torch.cuda.synchronize()

start = time.perf_counter()

output_without_cache = generate(
    model,
    prompt_ids,
    max_new_tokens,
    temperature=0,
    use_cache=False,
    seed=42
)

if device.type == "cuda":
    torch.cuda.synchronize()

time_without_cache = time.perf_counter() - start

# -------------------------
# Benchmark with KV cache
# -------------------------

if device.type == "cuda":
    torch.cuda.synchronize()

start = time.perf_counter()

output_with_cache = generate(
    model,
    prompt_ids,
    max_new_tokens,
    temperature=0,
    use_cache=True,
    seed=42
)

if device.type == "cuda":
    torch.cuda.synchronize()

time_with_cache = time.perf_counter() - start

# -------------------------
# Results
# -------------------------

print("Without KV cache:", time_without_cache, "seconds")
print("With KV cache:", time_with_cache, "seconds")

print(
    "Speedup:",
    time_without_cache / time_with_cache,
    "x"
)

print(
    "Outputs identical:",
    output_without_cache == output_with_cache
)
