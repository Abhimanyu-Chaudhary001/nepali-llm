"""Encode the cleaned corpus into flat binary token files for training.

Each row is encoded and followed by an EOS token (id 3), then all rows are
concatenated into one uint16 array per split.

Usage:  python src/tokenize_data.py [--model tokenizer/nepali_bpe_16000.model]
Output: tokens/train.bin, tokens/val.bin, tokens/meta.json

Load with:  np.memmap("tokens/train.bin", dtype=np.uint16, mode="r")
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data_clean"
OUT = ROOT / "tokens"
BATCH_ROWS = 100_000


def encode_split(sp: spm.SentencePieceProcessor, name: str) -> dict:
    src = CLEAN / f"{name}.parquet"
    dst = OUT / f"{name}.bin"
    eos = sp.eos_id()
    pf = pq.ParquetFile(src)
    n_rows = n_tokens = n_chars = 0
    t0 = time.time()
    with open(dst, "wb") as f:
        for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=["text"]):
            texts = batch.column("text").to_pylist()
            ids = sp.encode(texts, num_threads=os.cpu_count())
            flat = np.fromiter(
                (t for row in ids for t in (*row, eos)),
                dtype=np.uint16,
                count=sum(len(r) for r in ids) + len(ids),
            )
            flat.tofile(f)
            n_rows += len(texts)
            n_tokens += flat.size
            n_chars += sum(map(len, texts))
            print(f"  {name}: {n_rows:>10,} rows  {n_tokens:>13,} tokens  "
                  f"{time.time() - t0:6.0f}s", flush=True)
    return {"rows": n_rows, "tokens": n_tokens, "chars": n_chars,
            "chars_per_token": round(n_chars / max(n_tokens - n_rows, 1), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "tokenizer" / "nepali_bpe_16000.model"))
    args = ap.parse_args()

    sp = spm.SentencePieceProcessor(model_file=args.model)
    assert sp.vocab_size() < 2**16, "uint16 storage needs vocab < 65536"
    OUT.mkdir(exist_ok=True)

    meta = {"tokenizer": os.path.relpath(args.model, ROOT),
            "vocab_size": sp.vocab_size(), "dtype": "uint16",
            "pad_id": sp.pad_id(), "unk_id": sp.unk_id(),
            "bos_id": sp.bos_id(), "eos_id": sp.eos_id()}
    for name in ("val", "train"):
        meta[name] = encode_split(sp, name)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
