import json
from collections import Counter


def get_pair_frequencies(tokens):
    return Counter(zip(tokens, tokens[1:]))


def merge_pair(tokens, pair, new_token_id):
    a, b = pair
    merged = []
    i = 0
    n = len(tokens)
    while i < n:
        if i < n - 1 and tokens[i] == a and tokens[i + 1] == b:
            merged.append(new_token_id)
            i += 2
        else:
            merged.append(tokens[i])
            i += 1
    return merged


class BPETokenizer:

    def __init__(self):
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = []  # merges[k] = the pair that became id 256 + k

    def train(self, text, vocab_size, tie_break="smallest_id", verbose=False):
        if tie_break not in ("smallest_id", "first_occurrence"):
            raise ValueError("unknown tie_break: " + str(tie_break))

        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = []

        tokens = list(text.encode("utf-8"))

        while len(self.vocab) < vocab_size:
            frequencies = get_pair_frequencies(tokens)
            if not frequencies:
                break

            if tie_break == "smallest_id":
                best_pair = max(
                    frequencies,
                    key=lambda p: (frequencies[p], -p[0], -p[1]),
                )
            else:
                best_pair = max(frequencies, key=frequencies.get)

            new_token_id = 256 + len(self.merges)
            tokens = merge_pair(tokens, best_pair, new_token_id)
            self.vocab[new_token_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            self.merges.append(best_pair)

            if verbose and len(self.merges) % 100 == 0:
                print(f"completed {len(self.merges)} merges")

    def encode(self, text):
        tokens = list(text.encode("utf-8"))
        for k, pair in enumerate(self.merges):
            if len(tokens) < 2:
                break
            tokens = merge_pair(tokens, pair, 256 + k)
        return tokens

    def decode(self, ids):
        data = b"".join(self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")

    def save(self, path):
        data = {"format": "byte-bpe-v1", "merges": [list(p) for p in self.merges]}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tok = cls()
        for k, pair in enumerate(data["merges"]):
            pair = (int(pair[0]), int(pair[1]))
            tok.vocab[256 + k] = tok.vocab[pair[0]] + tok.vocab[pair[1]]
            tok.merges.append(pair)
        return tok