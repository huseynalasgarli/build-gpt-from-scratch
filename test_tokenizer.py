# hw1-build: caspian-7

from tokenizer import BPETokenizer

tokenizer = BPETokenizer.load("tokenizer.json")

with open("data/tinyshakespeare.txt", "r", encoding="utf-8") as file:
    text = file.read()

split_index = int(len(text) * 0.9)

train_text = text[:split_index]
val_text = text[split_index:]

encoded = tokenizer.encode(val_text)
decoded = tokenizer.decode(encoded)

print("Vocabulary size:", len(tokenizer.vocab))
print("Number of merges:", len(tokenizer.merges))

print("Holdout characters:", len(val_text))
print("Holdout tokens:", len(encoded))

print("Round-trip correct:", decoded == val_text)

# Calculate bytes per token
bytes_per_token = len(val_text.encode("utf-8")) / len(encoded)

print("Bytes per token:", bytes_per_token)