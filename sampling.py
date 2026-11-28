import torch
import torch.nn.functional as F


def apply_top_k(logits, top_k):

    # Find the top-k largest logits
    top_values, _ = torch.topk(
        logits,
        top_k
    )

    # Find the smallest value among top-k
    threshold = top_values[-1]

    # Remove logits outside top-k
    filtered_logits = logits.clone()

    filtered_logits[
        filtered_logits < threshold
    ] = float("-inf")

    return filtered_logits

def apply_top_p(logits, top_p):

    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")

    # Sort logits from highest to lowest
    sorted_logits, sorted_indices = torch.sort(
        logits,
        descending=True
    )

    # Convert sorted logits into probabilities
    sorted_probs = F.softmax(
        sorted_logits,
        dim=-1
    )

    # Calculate cumulative probabilities
    cumulative_probs = torch.cumsum(
        sorted_probs,
        dim=-1
    )

    # Identify tokens exceeding the threshold
    sorted_indices_to_remove = cumulative_probs > top_p

    # Keep the first token that crosses the threshold
    sorted_indices_to_remove[1:] = (
        sorted_indices_to_remove[:-1].clone()
    )

    sorted_indices_to_remove[0] = False

    # Map the sorted mask back to original token positions
    indices_to_remove = torch.zeros_like(
        sorted_indices_to_remove
    )

    indices_to_remove.scatter_(
        0,
        sorted_indices,
        sorted_indices_to_remove
    )

    # Remove filtered logits
    filtered_logits = logits.clone()

    filtered_logits[indices_to_remove] = float("-inf")

    return filtered_logits


def apply_repetition_penalty(logits, previous_tokens, penalty):
    """
    Discourage tokens that have already appeared.

    logits: [vocab_size]
    previous_tokens: token IDs that appeared previously
    penalty: repetition penalty (normally >= 1.0)
    """

    if penalty <= 0:
        raise ValueError("Penalty must be greater than 0")

    logits = logits.clone()

    # Apply the penalty only to tokens that appeared before
    for token_id in set(previous_tokens.tolist()):
        if logits[token_id] > 0:
            logits[token_id] /= penalty
        else:
            logits[token_id] *= penalty

    return logits


import torch
import torch.nn.functional as F


def sample_next_token(
    logits,
    previous_tokens,
    temperature=1.0,
    top_k=None,
    top_p=None,
    repetition_penalty=1.0
):

    if temperature <= 0:
        raise ValueError("Temperature must be positive")

    if top_k is not None:
        if not 1 <= top_k <= logits.size(-1):
            raise ValueError("Invalid top_k")

    if repetition_penalty < 1.0:
        raise ValueError("Repetition penalty must be >= 1.0")

    # 1. Repetition penalty
    if repetition_penalty != 1.0:
        logits = apply_repetition_penalty(
            logits,
            previous_tokens,
            repetition_penalty
        )

    # 2. Temperature
    logits = logits / temperature

    # 3. Top-K
    if top_k is not None:
        logits = apply_top_k(logits, top_k)

    # 4. Top-P
    if top_p is not None:
        logits = apply_top_p(logits, top_p)

    # 5. Softmax
    probabilities = F.softmax(logits, dim=-1)

    # 6. Sample
    next_token = torch.multinomial(
        probabilities,
        num_samples=1
    )

    return next_token
