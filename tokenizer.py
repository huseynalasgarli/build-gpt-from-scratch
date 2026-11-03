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

sample_tokens = list("abababab".encode("utf-8"))

frequencies = get_pair_frequencies(sample_tokens)

most_frequent_pair = max(frequencies, key=frequencies.get)

merged_tokens = merge_pair(
    sample_tokens,
    most_frequent_pair,
    256
)

print("Pair frequencies:", frequencies)
print("Selected pair:", most_frequent_pair)
print("Merged tokens:", merged_tokens)