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

        def train(self, text, vocab_size):

            tokens = list(text.encode("utf-8"))

            while len(self.vocab) < vocab_size:

                frequencies = get_pair_frequencies(tokens)

                if not frequencies:
                    break

                best_pair = max(frequencies, key=frequencies.get)

                new_token_id = len(self.vocab)

                tokens = merge_pair(tokens, best_pair, new_token_id)

                self.vocab[new_token_id] = (
                        self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
                )

                self.merges.append((best_pair, new_token_id))

tokenizer = BPETokenizer()

tokenizer.train("abababab", 260)

print("Vocabulary size:", len(tokenizer.vocab))
print("Merge rules:", tokenizer.merges)
print("New token 256:", tokenizer.vocab[256])