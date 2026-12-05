# HW1 - Build a GPT from Scratch

A small GPT-style language model written from scratch in PyTorch: byte-level BPE tokenizer, decoder-only model,
training pipeline, KV-cache generation, a bigram baseline and eight controlled experiments on Tiny Shakespeare.
Everything is under 5M parameters and runs on a free Colab T4.

## Project layout

| File / folder | Part | Purpose |
|---|---|---|
| `tokenizer.py` | A | `BPETokenizer`: `train`, `encode`, `decode`, `save`, `load`, `merges` |
| `model.py` | B | `GPTConfig`, `CausalSelfAttentionK`, `GPT` (`forward`, `num_params`) |
| `train.py` | C | Training pipeline, run with `--config` |
| `bigram.py` | C | Add-one bigram baseline, writes the `bigram` row of `runs.csv` |
| `generate.py` | D | `generate(...)` with KV cache, temperature, top-k, top-p |
| `tokenizer.json` | A | Trained tokenizer (1024 tokens = 256 bytes + 768 merges) |
| `configs/` | E | One JSON per run: S, M, L, A1-A5 |
| `logs/` | C/E | One CSV per run (created by `train.py`) |
| `runs.csv` | C/E | One row per finished run plus `bigram` |
| `data/input.txt` | - | Tiny Shakespeare (downloaded automatically if missing) |
| `tools/`, `tests/` | - | Helper scripts and checks, **not** part of the submission |
| `checkpoints/`, `cache/`, `figures/` | - | Created while running, **not** submitted |

## Quick start

```
pip install torch numpy matplotlib
python tests/test_tokenizer_only.py      # tokenizer checks (no torch needed)
python tests/test_interfaces.py          # model, cache, top-k/top-p, LR schedule
python bigram.py                         # baseline -> runs.csv
python train.py --config configs/M.json  # one run
./run_all.sh                             # bigram + S, M, L, A1-A5 + figures
```

After the runs:
```
python tools/make_figures.py   # figures/fig1_holdout_curves.png, fig2_scaling.png, prints numbers sheet
python tools/make_samples.py   # R4: 3 samples, 120 tokens, run L, temperature 0.8 -> samples.txt
python tools/bench_kv.py       # KV-cache speed-up for 120 new tokens on model M
python tools/r5_merges.py      # R5: first 10 merges and bytes per token on the holdout shard
python tools/check_submission.py
python tools/make_submission.py --name "Firstname Surname"
```

## Data and split
The text is read as UTF-8 and split by characters: first 90% = training text, last 10% = holdout shard
(1,003,854 / 111,540 characters). The tokenizer is trained on the training text only. Token ids are computed once
and cached in `cache/`.

## Tokenizer (`tokenizer.py`)
Byte-level BPE over the whole byte sequence (no pre-splitting). Merge k gets id 256+k; occurrences are replaced left
to right without overlap. Ties are broken by the smallest first id, then the smallest second id (rule A4).
`train(text, vocab_size, tie_break="first_occurrence")` switches to the alternative tie rule mentioned in the
homework's implementation note (see `OPEN_ISSUES.md`).

## Model (`model.py`)
Pre-LN decoder-only model: learned token + position embeddings, dropout, `L` blocks
(`x = x + Attn(LN1(x))`, `x = x + MLP(LN2(x))`), final LayerNorm, output layer tied to the token embedding.
Attention is written by hand: one `Linear(d, 3d)` for Q, K, V, scaled scores, causal mask, softmax, dropout,
output projection. No bias in Linear layers; GELU uses the tanh approximation; weights ~ N(0, 0.02).
`num_params()` counts unique parameters and equals `V*d + T*d + L*(12*d^2 + 4*d) + 2*d`
(936,192 for model M).

`forward(idx, targets=None)` returns `(logits [B, T, V], loss)`. The extra arguments `past_kvs` and `use_cache`
(used by the KV cache) return a third value, the per-layer keys and values.

Ablation switches in `GPTConfig`: `use_position_embedding=False` (A1) and `pre_layer_norm=False` (A2, post-LN).

## Training (`train.py`)
`python train.py --config configs/M.json` reads these keys: `run_id, n_layer, n_head, n_embd, block_size, dropout,
batch_size, max_steps, max_lr, warmup_steps, eval_interval, seed, ablation`.

- AdamW, betas (0.9, 0.95); weight decay 0.1 only on parameters with 2 or more dimensions.
- Learning rate: linear warm-up from 0 to `max_lr`, then cosine decay to `0.1 * max_lr` at `max_steps`.
  **The warm-up is always 137 steps** (required by the homework text); a different `warmup_steps` in a config is
  ignored and a note is printed.
- Global gradient-norm clipping at 1.0.
- Every `eval_interval` steps (and at the last step) the model is evaluated in eval mode on 50 random training
  and 50 random holdout batches. The same 50 batches are used at every evaluation, so values are comparable across steps.
- Best-holdout checkpoint -> `checkpoints/<run_id>.pt`.
- `logs/<run_id>.csv`: `step, train_loss, val_loss, lr, tokens_seen`
  (`val_loss` is the loss on the holdout shard).
- `runs.csv`: `run_id, n_layer, n_head, n_embd, block_size, max_lr, max_steps, ablation, params, best_val_loss,
  final_train_loss, tokens_per_sec, wall_time_min`. A row with the same `run_id` is replaced; a `runs.csv` in another
  format is moved to `runs.csv.old`.
- A run whose loss becomes NaN/inf stops, keeps its log and still gets a row (diverged runs are valid results).

`ablation` values that change the model: `no_position`, `post_ln`. Other values (`none`, `high_lr`, `no_dropout`,
`high_dropout`) are labels only; the change itself is in the other config keys.

## Runs

| run | change relative to M |
|---|---|
| S | 2 layers, 2 heads, d = 64 |
| M | 4 layers, 4 heads, d = 128 (reference) |
| L | 6 layers, 6 heads, d = 192 |
| A1 | no position embedding |
| A2 | post-LN |
| A3 | max_lr = 1e-2 |
| A4 | dropout 0.0 |
| A5 | dropout 0.2 |

## Baseline (`bigram.py`)
Counts of token pairs on the training ids, add-one smoothing, loss in nats per token. Add-one holdout loss is
4.9261, so the best GPT must reach 4.4335 or lower (10% below the baseline).

## Inference (`generate.py`)
```python
generate(model, prompt_ids, max_new_tokens, temperature=1.0, top_k=None, top_p=None,
         use_cache=True, seed=None) -> list[int]      # prompt_ids + new ids
```
- `temperature=0` is greedy arg-max. Otherwise logits are divided by the temperature, then top-k is applied,
  then top-p (the smallest set of most likely tokens whose probability is at least p; at least one token is kept).
- With `use_cache=True` the prompt is processed once, then only the newest token goes through the model while
  the keys/values of earlier positions are reused. Greedy output is identical with and without the cache.
- `prompt + max_new_tokens` must not exceed `block_size` (a `ValueError` is raised).
- `seed` makes sampling reproducible.

## Rules followed
Only the allowed PyTorch building blocks are used (`nn.Module`, `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`,
`nn.Dropout`, `F.gelu`, `F.softmax`, `F.cross_entropy`, `torch.optim.AdamW`); attention is written by hand.
Every `.py` file starts with `# hw1-build: caspian-7`. Modules have no side effects on import.

## Known caveats
See `OPEN_ISSUES.md` (tie rule, warm-up 137 vs 200, attention clarification). The model, training and generation
code was written without being executed by the author of this README's tooling, so run `tests/test_interfaces.py`
before starting the long runs.