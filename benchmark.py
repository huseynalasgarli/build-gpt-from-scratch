
import torch
import time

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

model = GPT(GPTConfig()).to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

prompt_ids = tokenizer.encode("First Citizen:")
# Warm-up
generate(
    model=model,
    prompt_ids=prompt_ids,
    max_new_tokens=80,
    temperature=0,
    use_cache=True
)

generate(
    model=model,
    prompt_ids=prompt_ids,
    max_new_tokens=80,
    temperature=0,
    use_cache=False
)

# Then run your existing benchmark
def benchmark(use_cache, repetitions=5):

    times = []

    for _ in range(repetitions):

        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        generate(
            model=model,
            prompt_ids=prompt_ids,
            max_new_tokens=80,
            temperature=0,
            use_cache=use_cache
        )

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        times.append(elapsed)

    return sum(times) / len(times)


cached_time = benchmark(True)
uncached_time = benchmark(False)

print("KV Cache benchmark")
print("------------------")

print(f"Cached average:   {cached_time:.4f} seconds")
print(f"Uncached average: {uncached_time:.4f} seconds")

print(
    f"Speedup: {uncached_time / cached_time:.2f}x"
)
