
# hw1-build: caspian-7

import torch
import torch.nn.functional as F


# -------------------------
# Temperature sampling
# -------------------------

def sample_next_token(logits, temperature=1.0):

    if temperature < 0:
        raise ValueError("Temperature cannot be negative")

    # Greedy decoding
    if temperature == 0:
        return int(torch.argmax(logits, dim=-1).item())

    # Adjust probabilities using temperature
    scaled_logits = logits / temperature

    probabilities = F.softmax(scaled_logits, dim=-1)

    # Randomly select one token
    next_token = torch.multinomial(
        probabilities,
        num_samples=1
    )

    return int(next_token.item())


# -------------------------
# Top-k sampling
# -------------------------

def apply_top_k(logits, top_k):

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    k = min(top_k, logits.size(-1))

    top_values, _ = torch.topk(logits, k, dim=-1)

    kth_value = top_values[..., -1:]

    return torch.where(
        logits < kth_value,
        float("-inf"),
        logits
    )


# -------------------------
# Top-p sampling
# -------------------------

def apply_top_p(logits, top_p):

    if not (0.0 < top_p <= 1.0):
        raise ValueError("top_p must be in (0, 1]")

    sorted_logits, sorted_indices = torch.sort(
        logits,
        descending=True,
        dim=-1
    )

    sorted_probs = F.softmax(sorted_logits, dim=-1)

    cumulative_probs = torch.cumsum(
        sorted_probs,
        dim=-1
    )

    prior_cumulative_probs = torch.zeros_like(
        cumulative_probs
    )

    prior_cumulative_probs[..., 1:] = (
        cumulative_probs[..., :-1]
    )

    sorted_indices_to_remove = (
        prior_cumulative_probs >= top_p
    )

    sorted_indices_to_remove[..., 0] = False

    sorted_logits = sorted_logits.masked_fill(
        sorted_indices_to_remove,
        float("-inf")
    )

    filtered_logits = torch.full_like(
        logits,
        float("-inf")
    )

    filtered_logits.scatter_(
        dim=-1,
        index=sorted_indices,
        src=sorted_logits
    )

    return filtered_logits


def apply_repetition_penalty(logits, previous_tokens, penalty):

    if penalty < 1.0:
        raise ValueError("Penalty must be >= 1.0")

    if penalty == 1.0:
        return logits

    logits = logits.clone()

    for token_id in set(previous_tokens.tolist()):

        if logits[token_id] > 0:
            logits[token_id] /= penalty
        else:
            logits[token_id] *= penalty

    return logits

# -------------------------
# Main generation function
# -------------------------

@torch.no_grad()
def generate(
    model,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    use_cache: bool = True,
    seed: int | None = None
) -> list[int]:

    # 1. Validate arguments

    if temperature < 0:
        raise ValueError("Temperature cannot be negative")

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative")

    if not prompt_ids:
        raise ValueError("Prompt cannot be empty")

    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive")

    if top_p is not None and not (0.0 < top_p <= 1.0):
        raise ValueError("top_p must be in (0, 1]")

    if repetition_penalty < 1.0:
        raise ValueError("repetition_penalty must be >= 1.0")
    # 2. Check context window

    total_length = len(prompt_ids) + max_new_tokens

    if total_length > model.config.block_size:
        raise ValueError("Generation exceeds block_size")

    # 3. Set random seed

    if seed is not None:
        torch.manual_seed(seed)

    # 4. Find model device

    device = next(model.parameters()).device

    # 5. Convert prompt into tensor

    idx = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device
    )

    # 6. Switch model to evaluation mode

    model.eval()

    # 7. Initialize KV cache

    past_kvs = None

    # 8. Prefill phase

    if use_cache:

        logits, _, past_kvs = model(
            idx,
            past_kvs=None,
            use_cache=True
        )

    # 9. Generation loop

    for step in range(max_new_tokens):

        # Get logits for the last position

        if use_cache:
            next_logits = logits[:, -1, :]
        else:
            logits, _ = model(idx)
            next_logits = logits[:, -1, :]

        # Remove batch dimension

        next_logits = next_logits.squeeze(0)

        # 1. Repetition penalty
        next_logits = apply_repetition_penalty(
            next_logits,
            idx[0],
            repetition_penalty
        )

        # 2. Greedy decoding or temperature
        if temperature == 0:

            next_token_id = int(
                torch.argmax(next_logits, dim=-1).item()
            )

        else:

            scaled_logits = next_logits / temperature

            # 3. Top-K
            if top_k is not None:
                scaled_logits = apply_top_k(
                    scaled_logits,
                    top_k
                )

            # 4. Top-P
            if top_p is not None:
                scaled_logits = apply_top_p(
                    scaled_logits,
                    top_p
                )

            # 5. Softmax + 6. Sampling
            next_token_id = sample_next_token(
                scaled_logits,
                temperature=1.0
            )

        # Convert token ID into tensor

        next_token = torch.tensor(
            [[next_token_id]],
            dtype=torch.long,
            device=device
        )

        # Append new token to sequence

        idx = torch.cat(
            (idx, next_token),
            dim=1
        )

        # Update KV cache for the next iteration

        if use_cache and step < max_new_tokens - 1:

            logits, _, past_kvs = model(
                next_token,
                past_kvs=past_kvs,
                use_cache=True
            )

    # 10. Return prompt + generated tokens

    return idx[0].tolist()
