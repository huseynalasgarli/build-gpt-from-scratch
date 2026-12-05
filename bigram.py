import argparse
import math

import numpy as np

from train import get_token_ids, update_runs_csv


def bigram_counts(ids, vocab_size):
    pair_index = ids[:-1] * vocab_size + ids[1:]
    return np.bincount(pair_index, minlength=vocab_size * vocab_size).reshape(vocab_size, vocab_size)


def bigram_loss(counts, ids, alpha=1.0):
    vocab_size = counts.shape[0]
    smoothed = counts + alpha
    probs = smoothed / smoothed.sum(axis=1, keepdims=True)
    chosen = probs[ids[:-1], ids[1:]]
    return float(-np.log(chosen).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/input.txt")
    parser.add_argument("--tokenizer", default="tokenizer.json")
    parser.add_argument("--runs-csv", default="runs.csv")
    args = parser.parse_args()

    tokenizer, train_ids, val_ids = get_token_ids(args.data, args.tokenizer)
    vocab_size = len(tokenizer.vocab)

    counts = bigram_counts(train_ids, vocab_size)
    train_loss = bigram_loss(counts, train_ids, alpha=1.0)
    val_loss = bigram_loss(counts, val_ids, alpha=1.0)

    print(f"bigram (add-one) train loss: {train_loss:.4f} nats/token")
    print(f"bigram (add-one) holdout loss: {val_loss:.4f} nats/token "
          f"(perplexity {math.exp(val_loss):.2f})")
    print(f"a GPT must reach a holdout loss <= {0.9 * val_loss:.4f} (10% lower)")

    update_runs_csv(args.runs_csv, {
        "run_id": "bigram", "n_layer": 0, "n_head": 0, "n_embd": 0, "block_size": 1,
        "max_lr": 0, "max_steps": 0, "ablation": "none",
        "params": vocab_size * vocab_size,          # size of the count table
        "best_val_loss": f"{val_loss:.6f}", "final_train_loss": f"{train_loss:.6f}",
        "tokens_per_sec": 0, "wall_time_min": 0,
    })


if __name__ == "__main__":
    main()