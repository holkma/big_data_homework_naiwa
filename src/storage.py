"""Typed data handoff and atomic writes."""

from pathlib import Path
import argparse
import os
import tempfile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

POSTS = pa.schema([
    ("symbol", pa.string()), ("ts", pa.timestamp("ns", tz="Asia/Shanghai")),
    ("title_raw", pa.string()), ("author_hash", pa.string()), ("read_cnt", pa.int32()),
    ("comment_cnt", pa.int32()), ("page", pa.int16()), ("crawl_ts", pa.timestamp("ns", tz="Asia/Shanghai")),
])
BARS_COLUMNS = ["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount", "turnover", "pct_chg"]


def write_parquet(frame: pd.DataFrame, path: Path, *, schema: pa.Schema | None = None, immutable: bool = False) -> None:
    if schema is not None and list(frame.columns) != schema.names:
        raise ValueError(f"Expected columns in order: {schema.names}")
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False, safe=True)
    if schema == POSTS and (table['ts'].null_count or table['title_raw'].null_count):
        raise ValueError("A raw post is missing its publication time or title")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        partial = Path(handle.name)
    try:
        pq.write_table(table, partial)
        if immutable and os.name == "nt":
            partial.rename(path)
        elif immutable:
            os.link(partial, path)
        else:
            partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def export_posts(batch_dir: Path, destination: Path) -> int:
    """Combine saved pages without changing any raw rows or replacing an export."""
    pages = sorted(batch_dir.glob("*/page-*.parquet"))
    if not pages:
        raise ValueError(f"No saved pages in {batch_dir}")
    combined = pd.concat((pd.read_parquet(page) for page in pages), ignore_index=True)
    write_parquet(combined, destination, schema=POSTS, immutable=True)
    return len(combined)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export a batch of saved posts as one immutable parquet.")
    parser.add_argument("batch", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(f"Saved {export_posts(args.batch, args.output)} rows to {args.output}")
