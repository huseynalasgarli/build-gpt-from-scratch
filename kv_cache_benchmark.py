# hw1-build: caspian-7

import torch
import time

from model import GPT, GPTConfig
from tokenizer import BPETokenizer
from generate import generate


# -------------------------
# Device
# -------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# -------------------------
# Load tokenizer
# -------------------------

tokenizer = BPETokenizer.load("tokenizer.json")


# -------------------------
# Load checkpoint (Model M)
# -------------------------

checkpoint = torch.load(
    "tests/checkpoints/m_model.pth",
    map_location=device,
    weights_only=False
)

config = GPTConfig()

model = GPT(config).to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# -------------------------
# Prepare prompt
# -------------------------

prompt = "First Citizen:"
prompt_ids = tokenizer.encode(prompt)

max_new_tokens = 120


# -------------------------
# Benchmark
# -------------------------

results = {}
outputs = {}
for use_cache in [False, True]:

    # Warm-up
    generate(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=20,
        temperature=0.0,
        use_cache=use_cache,
        seed=42
    )

    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    output = generate(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        use_cache=use_cache,
        seed=42
    )
    outputs[use_cache] = output
    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    results[use_cache] = elapsed

    print("\n" + "=" * 50)
    print("KV Cache:", use_cache)
    print("Generation time:", round(elapsed, 4), "seconds")
    print("Generated tokens:", max_new_tokens)
    print("Tokens per second:", round(max_new_tokens / elapsed, 2))


# -------------------------
# Comparison
# -------------------------

speedup = results[False] / results[True]

print("\n===== KV CACHE COMPARISON =====")

print("Without cache:", round(results[False], 4), "seconds")
print("With cache:", round(results[True], 4), "seconds")

print("Speedup:", round(speedup, 2), "x")
print("\n===== KV CACHE CORRECTNESS =====")

print(
    "Outputs identical:",
    outputs[False] == outputs[True]
)