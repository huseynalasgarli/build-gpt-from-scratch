# Build GPT from Scratch

A small, educational GPT-style (decoder-only Transformer) language model written from scratch in Python and PyTorch, trained on the Tiny Shakespeare corpus with a custom byte-pair-encoding (BPE) tokenizer.

This is a learning project, not a production-scale model. The baseline has 936,192 parameters, a 128-token context, and is trained for 3,000 steps on about 0.4 million tokens.

The full write-up is in `GPT_From_Scratch_Technical_Report.pdf` / `.docx`.

## What is implemented

- **Tokenizer** (`tokenizer.py`): byte-level BPE, 256 byte tokens + 768 merges = 1,024 tokens; trained on the training split only.
- **Model** (`model.py`): token and learned positional embeddings, multi-head causal self-attention, GELU MLP, LayerNorm (pre-LN, post-LN option), residual connections, dropout, tied output head, optional KV cache.
- **Training** (`train.py` and the experiment scripts): AdamW, linear warmup + cosine decay to 10% of peak, gradient clipping, periodic evaluation, best-checkpoint saving.
- **Bigram baseline** (`bigram.py`): count-based model with Laplace smoothing.
- **Generation** (`generate.py`, `sampling.py`): temperature, top-K, top-P, repetition penalty, KV cache.

## Setup

Python with PyTorch, NumPy, Pandas and Matplotlib. A CUDA GPU is optional but recommended.
Reported environment (author-reported): PyTorch 2.15.0+cu132, NVIDIA GeForce RTX 4060 Laptop GPU, PyCharm.

```
pip install torch numpy pandas matplotlib
```

## How to reproduce

```
python download_data.py          # downloads data/tinyshakespeare.txt
python train_tokenizer.py        # writes tokenizer.json
python test_tokenizer.py         # encode/decode round-trip check
python train.py                  # original baseline -> best_gpt_checkpoint.pth, training_log.csv
python training_analysis.py      # -> training_loss.png
```

Model-size and hyperparameter experiments (each writes `logs/<run>.csv`, `logs/<run>_config.json` and `tests/checkpoints/<run>*.pth`):

```
python s_model.py   python m_model.py   python l_model.py
python train_a1_no_position.py   python train_a2_post_ln.py   python train_a3_high_lr.py
python a5_no_dropout.py
```

Then combine and plot:

```
python combine_runs.py               # -> runs.csv
python compare_experiments.py        # results table
python combined_validation_plot.py   # -> combined_validation_loss.png
python model_sized_comparison.py     # -> model_size_comparison.png
python bigram.py                     # bigram statistics, smoothing results, bigram figures
```

Generation, attention and inference:

```
python temperature_experiment.py
python top_k_experiment.py
python top_p_experiment.py
python test_repetition_penalty.py
python test_attention.py             # -> all_attention_heads.png
python kv_cache_test.py
python kv_cache_benchmark.py
```

## Project layout

| Path | Purpose |
|---|---|
| `model.py`, `tokenizer.py`, `generate.py`, `sampling.py` | Core implementation |
| `train.py`, `s_model.py`, `m_model.py`, `l_model.py`, `train_a*.py`, `a5_no_dropout.py` | Training scripts |
| `data/` | Tiny Shakespeare text |
| `logs/` | Per-run loss logs and configurations |
| `tests/checkpoints/` | Saved model weights per experiment |
| `runs.csv` | Combined log of all nine experiments |
| `*.png` | Figures used in the report |

## Key results (single seed, step 3,000)

| Model / experiment | Validation loss |
|---|---:|
| A3 - High Learning Rate | 3.6578 |
| Large GPT | 3.6909 |
| Medium GPT (baseline) | 3.7550 |
| A2 - Post-LayerNorm | 3.7885 |
| A5 - No Dropout | 3.7962 |
| A4 - No Dropout (High LR) | 3.8057 |
| A4 - High Dropout | 3.8431 |
| A1 - No Position Embeddings | 3.9093 |
| Small GPT | 4.2715 |
| Bigram, Laplace α = 0.1 | 4.4578 |

KV cache (120 tokens): 1.17x faster, identical output.

## Notes and caveats

- The original baseline (`train.py`, warmup 137 steps) and the Medium GPT in the experiments (`m_model.py`, warmup 200 steps) are two separate runs, with validation losses 3.7514 and 3.7550.
- `a4_no_dropout` used dropout 0 **and** peak learning rate 0.01, so it is not a clean dropout comparison.
- All results are single-seed on one small dataset; small differences should not be over-interpreted.
- The validation set (last 10% of the text) was also used for checkpoint selection; there is no separate test set.