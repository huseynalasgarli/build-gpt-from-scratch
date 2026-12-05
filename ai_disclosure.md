# AI Disclosure

**Student:** Hüseyn Ələsgərli
**AI Tools Used:** Gemini, Claude

* **Part A (Tokenizer):** `code generation` / `concepts` — I had the AI explain the byte-level BPE pair-counting and tie-breaking mechanics before generating the implementation, then personally verified the merge order and round-trip encoding/decoding tests.
* **Part B (Model):** `code generation` / `debugging` — I used AI to break down the Pre-LN Transformer block and causal masking math first, then reviewed the generated PyTorch modules line-by-line, fixed bugs (such as duplicate embedding calls and missing config attributes), and verified the exact parameter count formula.
* **Part C (Training Pipeline):** `code generation` / `debugging` — After asking the AI to explain AdamW weight-decay grouping and cosine warmup schedules, I adapted the generated training loop to run on my local setup and verified the generated CSV logs and bigram baseline.
* **Part D (Inference):** `code generation` / `concepts` — I asked the AI to explain KV-cache tensor concatenation and top-k/top-p filtering order before generating the inference loop, then tested that greedy decoding with `use_cache=True` and `use_cache=False` produced identical token outputs.
* **Part E (Experiments):** `debugging` / `concepts` — I configured and executed the scaling and ablation training runs myself, using AI to help troubleshoot configuration errors and interpret the validation loss trends across runs.
* **Part F (Report, Reflection, and README):** `concepts` / `code review` — I drafted the report answers, README, and reflections using my own `runs.csv` metrics and git commit hashes, using AI only to refine the phrasing and structure for clarity.