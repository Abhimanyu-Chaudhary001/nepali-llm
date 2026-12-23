# Nepali LLM

A small Nepali language model built from scratch, for learning. Each step of the pipeline is a short script you can read and run on a laptop (developed on an Apple M5 Mac with 16 GB RAM).

**Status:** data cleaning, tokenizer and tokenized dataset are done. The model and training loop are next.

## Pipeline

```
data/*.parquet ──► src/clean.py ──► data_clean/ ──► src/train_tokenizer.py ──► tokenizer/
                                         │                                        │
                                         └──────────► src/tokenize_data.py ◄──────┘
                                                              │
                                                              ▼
                                                tokens/train.bin, val.bin, meta.json
```

| Step | Script | What it does | Time |
|---|---|---|---|
| 1 | [`src/clean.py`](src/clean.py) | Unicode NFC, whitespace cleanup, drops rows under 20 characters or under 60% Devanagari, removes exact duplicates, makes a new train/val split | ~2 min |
| 2 | [`src/train_tokenizer.py`](src/train_tokenizer.py) | Trains a 16k SentencePiece BPE tokenizer on 2M cleaned rows | ~40 s |
| 3 | [`src/tokenize_data.py`](src/tokenize_data.py) | Encodes every row to token IDs, adds `</s>` after each, writes flat `uint16` files | ~1 min |

[`notebooks/01_data_cleaning.ipynb`](notebooks/01_data_cleaning.ipynb) shows each cleaning rule with real before/after examples and charts.

## Results so far

**Cleaning**

| | Rows | Characters |
|---|---|---|
| Raw | 13,409,411 | 2.72B |
| Cleaned | 6,225,811 (46%) | 2.00B |

- 4.6M rows were exact duplicates, mostly website boilerplate such as `प्रतिक्रिया दिनुहोस्`.
- 58.3% of the original test split also appeared in train. The new val split has no overlap with train.

**Tokenizer** (`tokenizer/nepali_bpe_16000.model`)

- 16,000 tokens, with byte fallback so no text becomes `<unk>`.
- 1.40 tokens per Nepali word, 4.59 characters per token.
- Special IDs: `<pad>`=0, `<unk>`=1, `<s>`=2, `</s>`=3.

**Tokenized data**

| Split | Rows | Tokens |
|---|---|---|
| train | 6,194,577 | 439,165,448 |
| val | 31,234 | 2,194,288 |

## Run it yourself

```bash
git clone https://github.com/Abhimanyu-Chaudhary001/nepali-llm.git
cd nepali-llm

# Python 3.12 environment
uv venv --python 3.12 --prompt "nepali llm" nepali-llm
source nepali-llm/bin/activate
uv pip install -r requirements.txt

# Raw data (2.8 GB) into data/
hf download Sakonii/nepalitext-language-model-dataset --repo-type dataset --include "data/*" --local-dir .

python src/clean.py
python src/train_tokenizer.py      # optional: the trained tokenizer is already in tokenizer/
python src/tokenize_data.py
```

Load the tokens for training:

```python
import numpy as np
train = np.memmap("tokens/train.bin", dtype=np.uint16, mode="r")
```

## Plan

1. ~~Data cleaning~~
2. ~~Tokenizer~~
3. Small GPT model in MLX (about 30–50M parameters), trained from scratch
4. Instruction tuning on Nepali question–answer data
5. Evaluation (perplexity, Belebele, FLORES-200)
6. Demo

## Data

The corpus is [Sakonii/nepalitext-language-model-dataset](https://huggingface.co/datasets/Sakonii/nepalitext-language-model-dataset) (OSCAR, CC-100 and Nepali Wikipedia, CC0). Its card, with the citation, is in [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md). The data itself is not in this repo.
