"""Clean the raw Nepali corpus and write a leak-free train/val split.

Steps:
  1. Unicode NFC normalisation, collapse whitespace, strip.
  2. Drop rows shorter than MIN_CHARS (removes boilerplate like "हाम्रो बारेमा").
  3. Drop rows whose non-space characters are less than MIN_DEVANAGARI Devanagari.
  4. Exact dedup on the normalised text (across the original train AND test files).
  5. Deterministic hash split into train / val, rows shuffled by hash.

Usage:  python src/clean.py
Output: data_clean/train.parquet, data_clean/val.parquet
"""

import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "*.parquet"
OUT = ROOT / "data_clean"

MIN_CHARS = 20
MIN_DEVANAGARI = 0.6  # fraction of non-space chars in U+0900..U+097F
VAL_PER_MILLE = 5  # 0.5% of rows go to validation


def main() -> None:
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    con = duckdb.connect()
    con.sql("SET memory_limit = '8GB'")
    con.sql(f"SET temp_directory = '{OUT / '.duckdb_tmp'}'")

    con.sql(f"""
        CREATE TEMP TABLE clean AS
        WITH norm AS (
            SELECT trim(regexp_replace(nfc_normalize(text), '\\s+', ' ', 'g')) AS text
            FROM read_parquet('{RAW}')
        ),
        scored AS (
            SELECT text,
                   length(replace(text, ' ', '')) AS n_chars,
                   length(regexp_replace(text, '[^\\x{{0900}}-\\x{{097F}}]', '', 'g')) AS n_deva
            FROM norm
        )
        SELECT DISTINCT text
        FROM scored
        WHERE length(text) >= {MIN_CHARS}
          AND n_deva >= {MIN_DEVANAGARI} * n_chars
    """)

    con.sql(f"""
        CREATE TEMP TABLE split AS
        SELECT text, hash(text) AS h,
               (hash(text) % 1000) < {VAL_PER_MILLE} AS is_val
        FROM clean
    """)

    for name, cond in (("train", "NOT is_val"), ("val", "is_val")):
        path = OUT / f"{name}.parquet"
        con.sql(f"""
            COPY (SELECT text FROM split WHERE {cond} ORDER BY h)
            TO '{path}' (FORMAT parquet, ROW_GROUP_SIZE 100000, COMPRESSION zstd)
        """)

    raw_rows, raw_chars = con.sql(
        f"SELECT count(*), sum(length(text)) FROM read_parquet('{RAW}')"
    ).fetchall()[0]
    print(f"raw:   {raw_rows:>12,} rows  {raw_chars:>15,} chars")
    for name in ("train", "val"):
        rows, chars = con.sql(
            f"SELECT count(*), sum(length(text)) FROM '{OUT / name}.parquet'"
        ).fetchall()[0]
        print(f"{name:6} {rows:>12,} rows  {chars:>15,} chars")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
