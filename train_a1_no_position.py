# hw1-build: caspian-7

import os
import torch
from model import GPTConfig, GPT
import math
import csv
import json
from tokenizer import BPETokenizer

# -------------------------
# Configuration
# -------------------------
torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

batch_size = 32
block_size = 128
eval_interval = 500
max_steps = 3000
max_lr = 1e-3
warmup_steps = 200
eval_iters = 50

log_file = "logs/a1_no_position.csv"
checkpoint_file = "tests/checkpoints/a1_no_position.pth"
final_checkpoint_file = "tests/checkpoints/a1_no_position_final.pth"
config_file = "logs/a1_no_position_config.json"

os.makedirs("logs", exist_ok=True)
os.makedirs("tests/checkpoints", exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# -------------------------
# Load encoded data
# -------------------------

tokenizer = BPETokenizer.load("tokenizer.json")

with open("data/tinyshakespeare.txt", "r", encoding="utf-8") as f:
    text = f.read()

split_index = int(len(text) * 0.9)

train_data = torch.tensor(
    tokenizer.encode(text[:split_index]),
    dtype=torch.long
)

val_data = torch.tensor(
    tokenizer.encode(text[split_index:]),
    dtype=torch.long
)

train_data = train_data.to(device)
val_data = val_data.to(device)

# -------------------------
# Batch generation
# -------------------------

def get_batch(data):
    ix = torch.randint(
        len(data) - block_size,
        (batch_size,),
        device=device
    )

    x = torch.stack([
        data[i:i + block_size] for i in ix
    ])

    y = torch.stack([
        data[i + 1:i + block_size + 1] for i in ix
    ])

    return x, y

# -------------------------
# Evaluation
# -------------------------

@torch.no_grad()
def estimate_loss(model):

    model.eval()

    results = {}

    for split, data in [
        ("train", train_data),
        ("val", val_data)
    ]:

        losses = torch.zeros(eval_iters, device=device)

        for k in range(eval_iters):

            x, y = get_batch(data)

            _, loss = model(x, y)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results

# -------------------------
# Initialize model
# -------------------------

# A1M: Medium model WITHOUT positional embeddings
config = GPTConfig(
    vocab_size=1024,
    block_size=block_size,
    n_layer=4,
    n_head=4,
    n_embd=128,
    dropout=0.1,
    use_position_embedding=False,
    pre_layer_norm=True
)

model = GPT(config).to(device)

decay_params = [
    p for p in model.parameters()
    if p.requires_grad and p.dim() >= 2
]

no_decay_params = [
    p for p in model.parameters()
    if p.requires_grad and p.dim() < 2
]

optimizer = torch.optim.AdamW(
    [
        {
            "params": decay_params,
            "weight_decay": 0.1
        },
        {
            "params": no_decay_params,
            "weight_decay": 0.0
        }
    ],
    lr=max_lr,
    betas=(0.9, 0.95)
)


def get_lr(step):

    if step < warmup_steps:
        return max_lr * step / warmup_steps

    decay_ratio = (
        step - warmup_steps
    ) / (
        max_steps - warmup_steps
    )

    decay_ratio = min(decay_ratio, 1.0)

    coefficient = 0.1 + 0.9 * 0.5 * (
        1.0 + math.cos(math.pi * decay_ratio)
    )

    return max_lr * coefficient

best_val_loss = float("inf")

with open(log_file, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "step",
        "train_loss",
        "val_loss",
        "learning_rate"
    ])

training_config = {
    "batch_size": batch_size,
    "block_size": block_size,
    "max_steps": max_steps,
    "max_lr": max_lr,
    "warmup_steps": warmup_steps,
    "eval_interval": eval_interval,
    "eval_iters": eval_iters,
    "weight_decay": 0.1,
    "betas": [0.9, 0.95],
    "gradient_clip": 1.0,
    "model_config": config.__dict__
}

with open(config_file, "w") as file:
    json.dump(training_config, file, indent=4)

# -------------------------
# Training loop
# -------------------------

for iteration in range(max_steps):

    if iteration % eval_interval == 0:

        losses = estimate_loss(model)

        print(
            f"Step {iteration}: "
            f"Train loss {losses['train']:.4f}, "
            f"Val loss {losses['val']:.4f}, "
            f"LR {get_lr(iteration):.6f}"
        )

        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config.__dict__,
                    "step": iteration,
                    "best_val_loss": best_val_loss
                },
                checkpoint_file
            )

            print("Best checkpoint saved!")

        with open(log_file, "a", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                iteration,
                losses["train"],
                losses["val"],
                get_lr(iteration)
            ])

    # Get current learning rate
    current_lr = get_lr(iteration)

    for param_group in optimizer.param_groups:
        param_group["lr"] = current_lr

    # Get training batch
    x, y = get_batch(train_data)

    # Clear gradients
    optimizer.zero_grad(set_to_none=True)

    # Forward pass
    _, loss = model(x, y)

    # Backpropagation
    loss.backward()

    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0
    )

    # Update parameters
    optimizer.step()

print("Training completed!")

# Final evaluation
losses = estimate_loss(model)

print(
    f"Final results: "
    f"Train loss {losses['train']:.4f}, "
    f"Val loss {losses['val']:.4f}"
)

with open(log_file, "a", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        max_steps,
        losses["train"],
        losses["val"],
        get_lr(max_steps)
    ])

if losses["val"] < best_val_loss:
    best_val_loss = losses["val"]

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config.__dict__,
            "step": max_steps,
            "best_val_loss": best_val_loss
        },
        checkpoint_file
    )

    print("Final best checkpoint saved!")

# -------------------------
# Save final checkpoint
# -------------------------

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "config": config.__dict__,
    },
    final_checkpoint_file
)

print("Model saved successfully!")