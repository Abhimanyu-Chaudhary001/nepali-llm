"""Train a SentencePiece BPE tokenizer on the cleaned Nepali corpus.

Usage:  python src/train_tokenizer.py [--vocab 16000] [--sample 2000000]
Output: tokenizer/nepali_bpe_<vocab>.model and .vocab
"""

import argparse
import os
import time
from pathlib import Path

import duckdb
import sentencepiece as spm

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "data_clean" / "train.parquet"
OUT = ROOT / "tokenizer"

# Fixed ids so every later script can rely on them.
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=16000)
    ap.add_argument("--sample", type=int, default=2_000_000, help="rows to train on")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    sample_txt = OUT / "spm_sample.txt"
    prefix = OUT / f"nepali_bpe_{args.vocab}"

    t0 = time.time()
    # Random sample of rows, one per line (clean.py already removed newlines).
    rows = duckdb.sql(
        f"SELECT text FROM '{TRAIN}' USING SAMPLE {args.sample} ROWS (reservoir, 42)"
    ).fetchall()
    with open(sample_txt, "w", encoding="utf-8") as f:
        for (text,) in rows:
            f.write(text + "\n")
    print(f"wrote {len(rows):,} sample rows in {time.time() - t0:.0f}s")

    spm.SentencePieceTrainer.train(
        input=str(sample_txt),
        model_prefix=str(prefix),
        model_type="bpe",
        vocab_size=args.vocab,
        character_coverage=0.9995,
        byte_fallback=True,  # unseen chars become bytes, never <unk>
        split_digits=True,  # numbers tokenised digit by digit
        normalization_rule_name="identity",  # text is already NFC; don't NFKC it
        remove_extra_whitespaces=False,
        max_sentence_length=16384,
        pad_id=PAD_ID,
        unk_id=UNK_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        num_threads=os.cpu_count(),
        train_extremely_large_corpus=False,
        minloglevel=1,
    )
    sample_txt.unlink()
    print(f"trained {prefix}.model in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
