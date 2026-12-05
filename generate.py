import torch
import torch.nn.functional as F


def _filter_top_k(logits, k):
    k = min(k, logits.size(-1))
    values, indices = torch.topk(logits, k)
    out = torch.full_like(logits, float("-inf"))
    out[indices] = values
    return out


def _filter_top_p(logits, p):

    probs = F.softmax(logits, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    # a token is dropped if the probability mass *before* it already reaches p
    drop = (cumulative - sorted_probs) >= p
    drop[0] = False
    out = logits.clone()
    out[sorted_idx[drop]] = float("-inf")
    return out


def _next_token(logits, temperature, top_k, top_p, generator):
    if temperature == 0:
        return int(torch.argmax(logits).item())

    logits = logits / temperature
    if top_k is not None:
        logits = _filter_top_k(logits, top_k)
    if top_p is not None:
        logits = _filter_top_p(logits, top_p)

    probs = F.softmax(logits, dim=-1).cpu()
    return int(torch.multinomial(probs, 1, generator=generator).item())


@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens, temperature=1.0, top_k=None,
             top_p=None, use_cache=True, seed=None):
    prompt_ids = [int(t) for t in prompt_ids]
    if len(prompt_ids) == 0:
        raise ValueError("prompt_ids must contain at least one token")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be >= 1")
    if top_p is not None and not (0 < top_p <= 1):
        raise ValueError("top_p must be in (0, 1]")
    block_size = model.config.block_size
    if len(prompt_ids) + max_new_tokens > block_size:
        raise ValueError(
            f"prompt + new tokens ({len(prompt_ids) + max_new_tokens}) exceeds block_size ({block_size})"
        )

    generator = None
    if seed is not None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    ids = list(prompt_ids)
    past = None

    for _ in range(max_new_tokens):
        if use_cache:
            if past is None:
                inp = torch.tensor([ids], dtype=torch.long, device=device)      # prefill
            else:
                inp = torch.tensor([[ids[-1]]], dtype=torch.long, device=device)
            logits, _, past = model(inp, past_kvs=past, use_cache=True)
        else:
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            logits, _ = model(inp)

        ids.append(_next_token(logits[0, -1], temperature, top_k, top_p, generator))

    if was_training:
        model.train()
    return ids