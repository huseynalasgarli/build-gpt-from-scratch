import json

def get_pair_frequencies(tokens):
    pairs = {}

    for i in range(len(tokens) - 1):
        pair = (tokens[i], tokens[i + 1])

        if pair not in pairs:
            pairs[pair] = 0

        pairs[pair] += 1

    return pairs

def merge_pair(tokens, pair, new_token_id):
    merged_tokens = []
    i = 0

    while i < len(tokens):

        if (
            i < len(tokens) - 1
            and tokens[i] == pair[0]
            and tokens[i + 1] == pair[1]
        ):
            merged_tokens.append(new_token_id)
            i += 2

        else:
            merged_tokens.append(tokens[i])
            i += 1

    return merged_tokens

class BPETokenizer:

    def __init__(self):
        self.vocab = {
            i: bytes([i])
            for i in range(256)
        }
        self.merges = []

    # Un-indented to align with __init__
    def train(self, text, vocab_size):

        tokens = list(text.encode("utf-8"))

        while len(self.vocab) < vocab_size:

            frequencies = get_pair_frequencies(tokens)

            if not frequencies:
                break

            # Select the most frequent pair.
            # In a tie, Python preserves the first inserted pair.
            best_pair = max(
                frequencies,
                key=lambda pair: (
                    frequencies[pair],
                    -pair[0],
                    -pair[1]
                )
            )
            new_token_id = 256 + len(self.merges)

            tokens = merge_pair(tokens, best_pair, new_token_id)

            self.vocab[new_token_id] = (
                    self.vocab[best_pair[0]] +
                    self.vocab[best_pair[1]]
            )

            # Store only the pair, as required by the homework.
            self.merges.append(best_pair)

    def encode(self, text):

        tokens = list(text.encode("utf-8"))

        for k, pair in enumerate(self.merges):
            new_token_id = 256 + k

            tokens = merge_pair(
                tokens,
                pair,
                new_token_id
            )

        return tokens

    def decode(self, token_ids):

        decoded_bytes = b""

        for token_id in token_ids:
            decoded_bytes += self.vocab[token_id]

        return decoded_bytes.decode("utf-8", errors="replace")

    def save(self, path):

        data = {
            "merges": [
                list(pair)
                for pair in self.merges
            ]
        }

        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4)

    @classmethod
    def load(cls, path):

        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        tokenizer = cls()

        for k, pair in enumerate(data["merges"]):
            pair = tuple(pair)
            new_token_id = 256 + k

            tokenizer.vocab[new_token_id] = (
                    tokenizer.vocab[pair[0]] +
                    tokenizer.vocab[pair[1]]
            )

            tokenizer.merges.append(pair)

        return tokenizer


tokenizer = BPETokenizer()

tokenizer.train("abababab", 260)

print("Vocabulary size:", len(tokenizer.vocab))
print("Merge rules:", tokenizer.merges)

encoded = tokenizer.encode("abababab")
decoded = tokenizer.decode(encoded)

print("Encoded:", encoded)
print("Decoded:", decoded)
print("Correct:", decoded == "abababab")

tokenizer.save("tokenizer_test.json")

loaded = BPETokenizer.load("tokenizer_test.json")

print("Loaded correctly:", loaded.decode(loaded.encode("abababab")))


test_tokens = [98, 97, 97, 98]

frequencies = get_pair_frequencies(test_tokens)

best_pair = max(
    frequencies,
    key=lambda pair: (
        frequencies[pair],
        -pair[0],
        -pair[1]
    )
)

print("Frequencies:", frequencies)
print("Selected pair:", best_pair)