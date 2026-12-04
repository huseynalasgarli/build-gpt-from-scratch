
import torch

# Load your trained tokenizer
from tokenizer import BPETokenizer

tokenizer = BPETokenizer.load("../tokenizer.json")

# Read dataset
with open("../data/tinyshakespeare.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Split 90% training, 10% holdout
split_index = int(len(text) * 0.9)

train_text = text[:split_index]
val_text = text[split_index:]

# Encode both splits
train_data = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
val_data = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)

# Configuration
block_size = 128
batch_size = 32

def get_batch(data):

    # Random starting positions
    ix = torch.randint(
        len(data) - block_size - 1,
        (batch_size,)
    )

    # Input sequences
    x = torch.stack([
        data[i:i + block_size] for i in ix
    ])

    # Shifted targets
    y = torch.stack([
        data[i + 1:i + block_size + 1] for i in ix
    ])

    return x, y


# Generate a training batch
x, y = get_batch(train_data)

print("Training data:", train_data.shape)
print("Validation data:", val_data.shape)
print("Input batch:", x.shape)
print("Target batch:", y.shape)
print("First input sequence:", x[0])
print("First target sequence:", y[0])
