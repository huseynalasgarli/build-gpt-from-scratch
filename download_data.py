# hw1-build: caspian-7

from urllib.request import urlopen

url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

response = urlopen(url)
text = response.read().decode("utf-8")

with open("data/tinyshakespeare.txt", "w", encoding="utf-8") as file:
    file.write(text)

print("Dataset downloaded successfully!")
print("Characters:", len(text))
print("First 200 characters:")
print(text[:200])

split_index = int(len(text) * 0.9)

train_text = text[:split_index]
val_text = text[split_index:]

print("Total characters:", len(text))
print("Training characters:", len(train_text))
print("Holdout shard characters:", len(val_text))