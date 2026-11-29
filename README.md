# GPT-2 From Scratch in PyTorch: a Small Python Programmer

A modular, end-to-end implementation of the **GPT-2** transformer architecture built from scratch in PyTorch, trained to be a small **Python programming assistant**. Ask it for a Python function and it writes the code, wrapped in `<|code|>...<|endcode|>`, often followed by a plain-English explanation. It still answers general questions too.

Training runs in two stages: **Stage 1 Pre-Training** (learning English *and* Python) and **Stage 2 Supervised Fine-Tuning** (learning to answer questions and write code on request). The default preset is sized for older consumer NVIDIA GPUs (**Pascal, `sm_61`, 4 GB, fp32**). An analytics notebook is included for looking inside the trained model.

## Capabilities

- **Write Python from a prompt:** `Write a Python function to reverse a string and explain what it does.`
- **Explain code:** pretraining pairs each function with its docstring, so the model learns to follow code with an `Explanation: ...` line.
- **General Q&A:** instruction following in plain English, learned from Alpaca and Dolly.
- **Code-aware tokenizer:** the GPT-2 BPE tokenizer is extended with chat/code special tokens and single-token Python indentation (2, 4, 8, 12, 16 spaces), so indented code costs far fewer tokens.

| Token | Purpose |
|---|---|
| `<\|question\|>` / `<\|answer\|>` | Mark the user prompt and the model's reply |
| `<\|code\|>` / `<\|endcode\|>` | Wrap a block of Python code |
| `<\|pad\|>` | Padding for fixed-length SFT batches |
| `"  "`, `"    "`, ... `16 spaces` | Python indentation as a single token |

## Training Data

### Stage 1: Pre-Training (~180M tokens, one epoch)

| Dataset | Amount | What it teaches |
|---|---|---|
| [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext) | full train split (~120M tokens), detokenized back to normal spacing | General English and world knowledge |
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | 20M-token slice | Simple, clean grammar |
| [CodeSearchNet Python](https://huggingface.co/datasets/Nan-Do/code-search-net-python) | 40M-token slice (~410k functions available) | Python syntax and idioms. Each function is formatted as `<\|code\|>...<\|endcode\|>` followed by `Explanation: <docstring prose>` |

For CodeSearchNet, the inline docstring is removed from the function body and its prose (without `:param`, `Args:`, etc.) is moved after the code as an explanation. This way the model learns the pattern *code → explanation* without seeing the same text twice.

### Stage 2: Supervised Fine-Tuning

| Dataset | What it teaches |
|---|---|
| [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | General instruction following (examples without an `input` field) |
| [Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | Human-written answers (examples without a context passage) |
| [Python Code Instructions 18k](https://huggingface.co/datasets/iamtarun/python_code_instructions_18k_alpaca) | Direct *instruction → Python code* |
| [CodeSearchNet Python](https://huggingface.co/datasets/Nan-Do/code-search-net-python) (first 25k functions) | *"Write a Python function to {docstring summary} and explain what it does."* → code + explanation |

Every example is formatted as `<|question|>{question}\n<|answer|> {answer}<|endoftext|>`. Markdown ```` ``` ```` fences in answers are converted to `<|code|>...<|endcode|>`. The question and padding are masked with `-100`, so the loss only covers the answer. Examples longer than `seq_len` are skipped.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r install.txt
```
On older Pascal GPUs (`sm_61`, e.g. the GTX 10-series), the default torch wheels no longer support the architecture. Install the CUDA 12.6 build noted at the top of `install.txt` instead.

### 2. Configure Hyperparameters (`meta.py`)
The default preset targets a **Pascal-class GPU with 4 GB of VRAM (fp32)**: `embed_dim=512`, `seq_len=256`, `n_heads=8`, `n_blocks=8`, `batch_size=8` with `grad_accum=4` (~51M params, vocabulary of 50,267 tokens). The full 124M GPT-2 preset for an A100 is kept commented out in the same file.

> **Upgrading from an earlier version?** The tokenizer and prompt format changed. Delete old cached datasets (`*.pt` such as `wikitext.pt`, `tinystories.pt`, `alpaca.pt`, `dolly.pt`) and old checkpoints so they are rebuilt with the new tokenizer. Also delete the SFT caches if you change `seq_len`.

### 3. Run Both Stages
```bash
python run_training.py   # pretraining.py, then supertuning.py, each in its own process
```

### 4. Stage 1: Pre-Training (Base Model)
```bash
python pretraining.py
```
- Trains from random weights on the **WikiText-103 + TinyStories + CodeSearchNet Python** mix. The data is cached in `wikitext.pt`, `tinystories.pt` and `python_code.pt`.
- **Choosing the data:** change `tinystories_tokens` and `python_tokens` in `get_pretrain_mix()` (`databuilder.py`). Set either to `0` to drop that source.
- One epoch, `lr=6e-4`, no dropout, with a held-out validation split. The output is **`gpt2_pretrain.pt`**.

### 5. Stage 2: Supervised Fine-Tuning (Q&A + Python Model)
```bash
python supertuning.py
```
- Builds the SFT mix with `get_sft_mix()`: **Alpaca + Dolly + Python QA**, cached in `alpaca.pt`, `dolly.pt` and `python_qa.pt`.
- Loads `gpt2_pretrain.pt` and trains for 5 epochs at `lr=3e-4`, with 5% held out for validation. Each epoch is saved as `gpt2_qa_ep{N}.pt`, and the epoch with the best validation loss as **`gpt2_qa.pt`**.

### 6. Chat With the Model (`test.py`)
```bash
python test.py
```
Interactive loop that wraps your input as `<|question|>...\n<|answer|>`, streams the answer and prints its perplexity. Try prompts such as:
```text
You: Write a Python function to check if a number is prime and explain what it does.
You: Write a Python program to sort a list of dictionaries by a key.
You: What is the capital of France?
```

---

## Project Structure

```text
├── meta.py            # Hyperparameters, extended tokenizer (special + indentation tokens), device
├── model.py           # GPT-2 architecture & generate()
├── databuilder.py     # Pretraining mix (WikiText / TinyStories / Python) and SFT mix (Alpaca / Dolly / Python QA)
├── train.py           # Shared training loop (AdamW, warmup + cosine LR, grad accumulation, clipping)
├── pretraining.py     # Stage 1: base model
├── supertuning.py     # Stage 2: SFT
├── run_training.py    # Runs both stages back to back
├── test.py            # Interactive inference
├── analytics.ipynb    # Model inspection & plots (see below)
└── install.txt        # Dependencies
```

## Core Highlights

- **Architecture (`model.py`):** causal multi-head self-attention (`scaled_dot_product_attention`), Pre-LayerNorm blocks, GELU MLP, learned positional embeddings, and **weight tying** between the token embedding and the output head. Uses GPT-2-style init with scaled-down residual projections.
- **Training (`train.py`):** AdamW (no weight decay on biases or LayerNorm), linear warmup followed by cosine decay, gradient accumulation, gradient clipping at 1.0, validation every epoch, and best-checkpoint saving.
- **Data (`databuilder.py`):** WikiText detokenization, docstring-to-explanation reformatting for Python functions, markdown fence → `<|code|>` conversion, and answer-only loss masking.
- **Generation:** temperature, top-k and top-p (nucleus) sampling, live streaming hooks, and perplexity scoring.

---

## Model Analytics (`analytics.ipynb`)

The notebook loads `gpt2_qa.pt` and produces the plots below.

- **Model summary (`torchinfo`):** layer shapes and parameter counts. torchinfo counts the tied embedding and output matrix twice and reports 76.8M. The real count is **51.07M** (`sum(p.numel() for p in model.parameters())`). About half of that is the 50257×512 vocabulary matrix.
- **Token embedding similarity:** cosine similarity between chosen word embeddings. The question is whether related words end up close together.
- **Positional embedding similarity:** cosine similarity between all 256 learned position vectors. The question is whether the model learned a sense of order.
- **Attention patterns:** each head's attention weights, recomputed with forward hooks because `scaled_dot_product_attention` does not return them. The question is which heads have learned specific jobs.

### Token embedding similarity
![Token embedding similarity](assets/token_similarity.png)

Semantic groups form clear blocks. The numbers *two/three/four* cluster together, as do the colors and *cat/dog/bird*. *apple–fruit* and *cat–dog* score highest at about 0.7. *company* stands apart from all of them, and *one* is weaker than the other numbers because it is also used as a pronoun ("no one").

### Positional embedding similarity
![Positional embedding similarity](assets/positional_similarity.png)

Similarity fades smoothly with distance from the diagonal, so nearby positions have similar vectors and the model has learned order. Position 0 and the last few positions are distinct from the rest, since they are the sequence boundaries.

### Attention: all heads
![Attention grid](assets/attention_grid.png)

The 8 layers × 8 heads are shown for `"The cat sat on the mat. The cat sat on the mat."` Each cell is a T×T map, with the current token as the row and the attended token as the column. Layer 0 heads spread attention broadly. Later layers develop sharp, specialized patterns. The yellow top-left pixel in every map is forced, since token 0 can only attend to itself.

### Attention: specialized heads
![Specialized attention heads](assets/attention_heads.png)

- **Layer 4, head 3, previous-token head:** about 88% of each token's attention goes to the token right before it.
- **Layer 6, head 7, induction head:** in the repeated half, each token attends to the token that *followed* its earlier copy. For example, the second "on" attends to the first "the". This copying mechanism is the basis of in-context learning, and it builds on previous-token heads like L4H3.
