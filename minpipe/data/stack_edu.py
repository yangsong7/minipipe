"""Materialize Stack-Edu (and The-Stack-v2) rows into actual code text.

These datasets ship only Software Heritage IDs (`blob_id`), not file contents — the bytes
live in SoftwareHeritage's public S3 bucket. This module fetches them (anonymous S3) and
adds a `text` column, following the official download recipe from the dataset cards.

Used two ways:
  - offline: scripts/prepare_corpus.py (fetch once, save_to_disk, reuse);
  - on-the-fly: build_cpt_dataset auto-calls materialize() when a `blob_id` column is seen.

Requires boto3 (see requirements.txt). The S3 client is created lazily, once per worker
process, so it survives datasets.map(num_proc=...).
"""
from __future__ import annotations

import gzip

_CLIENT = None  # per-process cached S3 client


def _client():
    global _CLIENT
    if _CLIENT is None:
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config

        _CLIENT = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    return _CLIENT


def download_one(blob_id: str, encoding: str = "utf-8") -> str:
    """Fetch one file's contents from SoftwareHeritage S3 by blob_id."""
    obj = _client().get_object(Bucket="softwareheritage", Key=f"content/{blob_id}")
    with gzip.GzipFile(fileobj=obj["Body"]) as fin:
        return fin.read().decode(encoding, errors="replace")


def needs_materialization(columns: list[str], text_key: str) -> bool:
    return text_key not in columns and "blob_id" in columns


def materialize(ds, text_key: str = "text", workers: int = 16):
    """Add `text_key` to a Stack-Edu/Stack-v2 dataset by downloading file contents.

    Rows whose download fails (deleted/unavailable blobs) get an empty string and are
    filtered out — a few misses per shard are expected and harmless.
    """
    def _fetch(row):
        try:
            row[text_key] = download_one(row["blob_id"], row.get("src_encoding", "utf-8"))
        except Exception:
            row[text_key] = ""
        return row

    ds = ds.map(_fetch, num_proc=workers, desc="fetching SWH contents")
    return ds.filter(lambda r: bool(r[text_key]))
