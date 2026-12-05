import argparse
import csv
import hashlib
import json
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from model import GPT, GPTConfig
from tokenizer import BPETokenizer

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

WARMUP_STEPS = 137

LOG_FIELDS = ["step", "train_loss", "val_loss", "lr", "tokens_seen"]
RUNS_FIELDS = ["run_id", "n_layer", "n_head", "n_embd", "block_size", "max_lr", "max_steps",
               "ablation", "params", "best_val_loss", "final_train_loss", "tokens_per_sec",
               "wall_time_min"]

DEFAULTS = {
    "run_id": "run", "n_layer": 4, "n_head": 4, "n_embd": 128, "block_size": 128,
    "dropout": 0.1, "batch_size": 32, "max_steps": 3000, "max_lr": 1e-3,
    "warmup_steps": 200, "eval_interval": 100, "eval_iters": 50, "seed": 42,
    "ablation": "none",
}


def read_text(path="data/input.txt", download=True):
    if not os.path.exists(path):
        if not download:
            raise FileNotFoundError(path)
        from urllib.request import urlopen
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with urlopen(DATA_URL) as response:
            raw = response.read()
        with open(path, "wb") as f:
            f.write(raw)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def split_text(text):
    cut = int(len(text) * 0.9)
    return text[:cut], text[cut:]


def get_token_ids(data_path="data/input.txt", tokenizer_path="tokenizer.json",
                  cache_dir="cache"):
    text = read_text(data_path)
    train_text, val_text = split_text(text)

    if os.path.exists(tokenizer_path):
        tokenizer = BPETokenizer.load(tokenizer_path)
    else:
        tokenizer = BPETokenizer()
        tokenizer.train(train_text, 1024)
        tokenizer.save(tokenizer_path)

    with open(tokenizer_path, "rb") as f:
        key = hashlib.sha1(f.read() + str(len(text)).encode()).hexdigest()[:12]
    cache_path = os.path.join(cache_dir, f"ids_{key}.npz")

    if os.path.exists(cache_path):
        data = np.load(cache_path)
        return tokenizer, data["train"].astype(np.int64), data["val"].astype(np.int64)

    train_ids = np.array(tokenizer.encode(train_text), dtype=np.int64)
    val_ids = np.array(tokenizer.encode(val_text), dtype=np.int64)
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(cache_path, train=train_ids.astype(np.int16), val=val_ids.astype(np.int16))
    return tokenizer, train_ids, val_ids


def get_batch(data, batch_size, block_size, generator, device):
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[s:s + block_size] for s in starts.tolist()])
    y = torch.stack([data[s + 1:s + block_size + 1] for s in starts.tolist()])
    return x.to(device), y.to(device)


def get_lr(step, max_lr, max_steps, warmup_steps=WARMUP_STEPS):
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return max_lr * (0.1 + 0.9 * cosine)


@torch.no_grad()
def estimate_loss(model, data, batch_size, block_size, device, iters, seed):
    was_training = model.training
    model.eval()
    generator = torch.Generator()
    generator.manual_seed(seed)
    total = 0.0
    for _ in range(iters):
        x, y = get_batch(data, batch_size, block_size, generator, device)
        _, loss = model(x, y)
        total += loss.item()
    if was_training:
        model.train()
    return total / iters


def update_runs_csv(path, row):
    rows = []
    if os.path.exists(path):
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            header = reader.fieldnames
            existing = list(reader)
        if header == RUNS_FIELDS:
            rows = [r for r in existing if r["run_id"] != str(row["run_id"])]
        else:
            os.replace(path, path + ".old")
            print(f"note: {path} had a different format; moved to {path}.old")
    rows.append({k: row[k] for k in RUNS_FIELDS})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUNS_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        user = json.load(f)
    cfg = dict(DEFAULTS)
    cfg.update(user)
    return cfg


def make_model_config(cfg, vocab_size):
    return GPTConfig(
        vocab_size=vocab_size,
        block_size=cfg["block_size"],
        n_layer=cfg["n_layer"],
        n_head=cfg["n_head"],
        n_embd=cfg["n_embd"],
        dropout=cfg["dropout"],
        use_position_embedding=(cfg["ablation"] != "no_position"),
        pre_layer_norm=(cfg["ablation"] != "post_ln"),
    )


def train(cfg, data_path="data/input.txt", tokenizer_path="tokenizer.json",
          log_dir="logs", runs_csv="runs.csv", ckpt_dir="checkpoints", device=None):
    run_id = str(cfg["run_id"])
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if int(cfg["warmup_steps"]) != WARMUP_STEPS:
        print(f"note: config warmup_steps={cfg['warmup_steps']} is ignored; "
              f"using the required {WARMUP_STEPS} warm-up steps")

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    if device == "cuda":
        torch.cuda.manual_seed_all(cfg["seed"])

    tokenizer, train_ids, val_ids = get_token_ids(data_path, tokenizer_path)
    train_data = torch.from_numpy(train_ids)
    val_data = torch.from_numpy(val_ids)

    model = GPT(make_model_config(cfg, len(tokenizer.vocab))).to(device)
    n_params = model.num_params()
    print(f"run {run_id}: {n_params:,} parameters on {device}")

    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg["max_lr"], betas=(0.9, 0.95),
    )

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{run_id}.csv")
    batch, block, max_steps = cfg["batch_size"], cfg["block_size"], cfg["max_steps"]
    tokens_per_step = batch * block

    train_gen = torch.Generator()
    train_gen.manual_seed(cfg["seed"])

    best_val = float("inf")
    final_train = float("nan")
    train_time = 0.0
    steps_done = 0
    diverged = False
    start = time.perf_counter()

    model.train()
    with open(log_path, "w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(LOG_FIELDS)

        for step in range(max_steps + 1):
            lr = get_lr(step, cfg["max_lr"], max_steps)

            if step % cfg["eval_interval"] == 0 or step == max_steps:
                tr = estimate_loss(model, train_data, batch, block, device,
                                   cfg["eval_iters"], cfg["seed"] + 1)
                va = estimate_loss(model, val_data, batch, block, device,
                                   cfg["eval_iters"], cfg["seed"] + 2)
                writer.writerow([step, f"{tr:.6f}", f"{va:.6f}", f"{lr:.8f}", step * tokens_per_step])
                log_file.flush()
                final_train = tr
                print(f"step {step:5d} | train {tr:.4f} | holdout {va:.4f} | lr {lr:.2e}")
                if not (math.isfinite(tr) and math.isfinite(va)):
                    diverged = True
                    break
                if va < best_val:
                    best_val = va
                    torch.save({"model": model.state_dict(), "config": asdict(model.config),
                                "step": step, "val_loss": va},
                               os.path.join(ckpt_dir, f"{run_id}.pt"))

            if step == max_steps:
                break

            t0 = time.perf_counter()
            for group in optimizer.param_groups:
                group["lr"] = lr
            x, y = get_batch(train_data, batch, block, train_gen, device)
            _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            loss_value = loss.item()           # also synchronises the GPU for timing
            train_time += time.perf_counter() - t0
            steps_done += 1
            if not math.isfinite(loss_value):
                diverged = True
                writer.writerow([step + 1, "nan", "nan", f"{lr:.8f}", (step + 1) * tokens_per_step])
                log_file.flush()
                final_train = float("nan")
                print(f"step {step}: loss is not finite, stopping (diverged run is kept)")
                break

    wall_min = (time.perf_counter() - start) / 60.0
    row = {
        "run_id": run_id, "n_layer": cfg["n_layer"], "n_head": cfg["n_head"],
        "n_embd": cfg["n_embd"], "block_size": block, "max_lr": cfg["max_lr"],
        "max_steps": max_steps, "ablation": cfg["ablation"], "params": n_params,
        "best_val_loss": f"{best_val:.6f}" if math.isfinite(best_val) else "nan",
        "final_train_loss": f"{final_train:.6f}" if math.isfinite(final_train) else "nan",
        "tokens_per_sec": f"{(steps_done * tokens_per_step) / max(train_time, 1e-9):.1f}",
        "wall_time_min": f"{wall_min:.2f}",
    }
    update_runs_csv(runs_csv, row)
    print("finished", row, "(diverged)" if diverged else "")
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", default="data/input.txt")
    parser.add_argument("--tokenizer", default="tokenizer.json")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-steps", type=int, default=None,
                        help="override max_steps (smoke tests only)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    train(cfg, data_path=args.data, tokenizer_path=args.tokenizer, device=args.device)


if __name__ == "__main__":
    main()