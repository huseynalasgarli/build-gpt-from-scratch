import torch

from generate import generate
from model import GPT, GPTConfig
from tokenizer import BPETokenizer


def main():
    tokenizer = BPETokenizer.load("tokenizer.json")
    ckpt = torch.load("checkpoints/L.pt", map_location="cpu")
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])

    prompt = tokenizer.encode("First Citizen:")
    out = []
    for seed in (1, 2, 3):
        ids = generate(model, prompt, 120, temperature=0.8, seed=seed)
        out.append(f"=== sample {seed} (run L, temperature 0.8, seed {seed}, 120 new tokens) ===\n"
                   + tokenizer.decode(ids) + "\n")
    with open("samples.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()