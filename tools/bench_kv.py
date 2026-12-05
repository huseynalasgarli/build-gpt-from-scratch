import statistics
import time

import torch

from generate import generate
from model import GPT, GPTConfig
from tokenizer import BPETokenizer


def timed(model, prompt, use_cache, device):
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    ids = generate(model, prompt, 120, temperature=0, use_cache=use_cache)
    if device == "cuda":
        torch.cuda.synchronize()
    return ids, time.perf_counter() - t0


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = BPETokenizer.load("tokenizer.json")
    ckpt = torch.load("checkpoints/M.pt", map_location="cpu")
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    prompt = tokenizer.encode("First Citizen:")

    for flag in (False, True):                     # warm-up
        generate(model, prompt, 20, temperature=0, use_cache=flag)

    times = {False: [], True: []}
    outputs = {}
    for _ in range(5):
        for flag in (False, True):
            ids, dt = timed(model, prompt, flag, device)
            times[flag].append(dt)
            outputs[flag] = ids

    slow, fast = statistics.median(times[False]), statistics.median(times[True])
    print(f"device: {device}")
    print(f"without cache: {slow:.4f} s  ({120 / slow:.1f} tokens/s)")
    print(f"with cache:    {fast:.4f} s  ({120 / fast:.1f} tokens/s)")
    print(f"speed-up: {slow / fast:.2f}x   identical outputs: {outputs[False] == outputs[True]}")


if __name__ == "__main__":
    main()