# hw1-build: caspian-7

from tokenizer import BPETokenizer

with open("data/tinyshakespeare.txt", "r", encoding="utf-8") as file:
    text = file.read()

split_index = int(len(text) * 0.9)
train_text = text[:split_index]

tokenizer = BPETokenizer()

tokenizer.train(train_text, 1024)

tokenizer.save("tokenizer.json")

print("Training complete!")
print("Vocabulary size:", len(tokenizer.vocab))
print("Number of merges:", len(tokenizer.merges))