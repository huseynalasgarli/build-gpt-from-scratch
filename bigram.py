# hw1-build: caspian-7

import torch
import math
from tokenizer import BPETokenizer
import matplotlib.pyplot as plt

# -------------------------
# Configuration
# -------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# -------------------------
# Load tokenizer
# -------------------------

tokenizer = BPETokenizer.load("tokenizer.json")

vocab_size = len(tokenizer.vocab)

print("Vocabulary size:", vocab_size)

# -------------------------
# Load dataset
# -------------------------

with open("data/tinyshakespeare.txt", "r", encoding="utf-8") as f:
    text = f.read()

split_index = int(len(text) * 0.9)

train_text = text[:split_index]
val_text = text[split_index:]

# Encode text
train_data = torch.tensor(
    tokenizer.encode(train_text),
    dtype=torch.long
)
# Previous token and the token that follows it
previous_tokens = train_data[:-1]
next_tokens = train_data[1:]

# Count every possible token-to-token transition
counts = torch.bincount(
    previous_tokens * vocab_size + next_tokens,
    minlength=vocab_size * vocab_size
).reshape(vocab_size, vocab_size)

print("Transition matrix shape:", counts.shape)
print("Total transitions:", counts.sum().item())
print("Non-zero transitions:", (counts > 0).sum().item())


val_data = torch.tensor(
    tokenizer.encode(val_text),
    dtype=torch.long
)

print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))

# -------------------------
# Visualize transition matrix
# -------------------------

plt.figure(figsize=(10, 8))

plt.imshow(
    torch.log1p(counts).cpu().numpy(),
    aspect="auto",
    cmap="viridis"
)

plt.colorbar(label="Log(Transition Count + 1)")

plt.xlabel("Next Token")
plt.ylabel("Previous Token")
plt.title("Bigram Transition Matrix")

plt.tight_layout()
plt.savefig("bigram_matrix.png")
plt.show()


# Find the 20 most frequent transitions
top_counts = torch.topk(counts.flatten(), k=20)

print("\nTop 20 most frequent transitions:")
print("-" * 50)

for count, index in zip(top_counts.values, top_counts.indices):
    previous_token = (index // vocab_size).item()
    next_token = (index % vocab_size).item()

    print(
        f"{previous_token} -> {next_token}: "
        f"{count.item()} occurrences"
    )


print("\nDecoded transitions:")
print("-" * 50)

for count, index in zip(top_counts.values, top_counts.indices):

    previous_token = (index // vocab_size).item()
    next_token = (index % vocab_size).item()

    previous_text = tokenizer.decode([previous_token])
    next_text = tokenizer.decode([next_token])

    print(
        f"'{previous_text}' -> '{next_text}': "
        f"{count.item()} occurrences"
    )



# -------------------------
# Original Bigram (No Smoothing)
# -------------------------

row_totals = counts.sum(dim=1, keepdim=True)

original_probs = counts.float() / row_totals.clamp(min=1)

# -------------------------
# Laplace Smoothing
# -------------------------

alpha = 1.0

smoothed_counts = counts.float() + alpha

smoothed_probs = smoothed_counts / smoothed_counts.sum(
    dim=1,
    keepdim=True
)

# -------------------------
# Evaluation
# -------------------------

@torch.no_grad()
def evaluate_bigram(prob_matrix, data):

    previous = data[:-1]
    next_tokens = data[1:]

    selected_probs = prob_matrix[previous, next_tokens]

    # Zero probability means infinite loss
    if (selected_probs == 0).any():
        return float("inf"), float("inf")

    loss = -torch.log(selected_probs).mean()
    perplexity = torch.exp(loss)

    return loss.item(), perplexity.item()


original_loss, original_ppl = evaluate_bigram(
    original_probs, val_data
)

smooth_loss, smooth_ppl = evaluate_bigram(
    smoothed_probs, val_data
)

print("\nBigram Comparison")
print("-----------------")
print(f"Original loss: {original_loss}")
print(f"Original perplexity: {original_ppl}")
print(f"Smoothed loss: {smooth_loss}")
print(f"Smoothed perplexity: {smooth_ppl}")

print("\nProbability checks:")
print("Original zero probabilities:",
      (original_probs == 0).sum().item())

print("Smoothed zero probabilities:",
      (smoothed_probs == 0).sum().item())

print("Maximum difference:",
      (original_probs - smoothed_probs).abs().max().item())


previous = val_data[:-1]
next_tokens = val_data[1:]

validation_counts = counts[
    previous,
    next_tokens
]

unseen = (validation_counts == 0).sum().item()

print("Total validation transitions:", len(validation_counts))
print("Unseen transitions:", unseen)


print("\nLaplace Smoothing Comparison")
print("-----------------------------")

for alpha in [0.01, 0.1, 1.0, 10.0]:

    smoothed_counts = counts.float() + alpha

    smoothed_probs = smoothed_counts / smoothed_counts.sum(
        dim=1,
        keepdim=True
    )

    loss, perplexity = evaluate_bigram(
        smoothed_probs,
        val_data
    )

    print(
        f"Alpha: {alpha:<5} "
        f"Loss: {loss:.4f} "
        f"Perplexity: {perplexity:.4f}"
    )


import matplotlib.pyplot as plt

alphas = [0.01, 0.1, 1.0, 10.0]
losses = []
perplexities = []

for alpha in alphas:
    smoothed_counts = counts.float() + alpha
    smoothed_probs = smoothed_counts / smoothed_counts.sum(
        dim=1, keepdim=True
    )

    loss, perplexity = evaluate_bigram(smoothed_probs, val_data)

    losses.append(loss)
    perplexities.append(perplexity)

plt.figure(figsize=(8, 5))
plt.plot(alphas, losses, marker="o")
plt.xscale("log")
plt.xlabel("Smoothing Alpha")
plt.ylabel("Validation Loss")
plt.title("Effect of Laplace Smoothing on Bigram Model")
plt.grid(True)
plt.savefig("smoothing_comparison.png")
plt.show()