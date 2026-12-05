import sys

sys.path.insert(0, ".")
from tokenizer import BPETokenizer


def main():
    with open("data/input.txt", "r", encoding="utf-8") as f:
        text = f.read()
    holdout = text[int(len(text) * 0.9):]

    tok = BPETokenizer.load("tokenizer.json")
    print("first 10 merges (id: left + right -> text):")
    for k in range(10):
        a, b = tok.merges[k]
        print(f"  {256 + k}: {tok.vocab[a]!r} + {tok.vocab[b]!r} -> {tok.vocab[256 + k]!r}")

    ids = tok.encode(holdout)
    n_bytes = len(holdout.encode("utf-8"))
    print(f"holdout shard: {n_bytes} bytes, {len(ids)} tokens, {n_bytes / len(ids):.4f} bytes per token")


if __name__ == "__main__":
    main()