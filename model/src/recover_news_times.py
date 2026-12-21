"""回填同批打分表的发布时间，并输出按链接核实的子样本。"""

import argparse
import json
from pathlib import Path

import pandas as pd

from config import SENT_END, SENT_START, TZ
from src.news import parse_page


def read_observations(directory: Path, from_html: bool) -> pd.DataFrame:
    columns = ["url", "title_raw", "ts"]
    if not from_html:
        return pd.concat([pd.read_csv(path, usecols=columns) for path in sorted(directory.glob("*.csv"))],
                         ignore_index=True)

    frames = []
    for path in sorted(directory.glob("*.html")):
        symbol, separator, page = path.stem.partition("_")
        if not (separator and len(symbol) == 6 and symbol.isdecimal() and page.isdecimal()):
            continue
        page_rows = parse_page(path.read_bytes(), symbol, int(page))
        if not page_rows.empty:
            frames.append(page_rows.loc[~page_rows["ts_guess"], columns])
    return pd.concat(frames, ignore_index=True)


def recover_times(scored: pd.DataFrame, observed: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    keys = ["url", "title_raw"]
    observed = observed[keys + ["ts"]].copy()
    times = pd.to_datetime(observed.pop("ts"), format="mixed", utc=True, errors="coerce").dt.tz_convert(TZ)
    observed["verified_ts"] = times
    start = pd.Timestamp(SENT_START, tz=TZ)
    end = pd.Timestamp(SENT_END, tz=TZ) + pd.Timedelta(days=1)
    observed = observed[times.ge(start) & times.lt(end)].dropna(subset=keys).drop_duplicates()
    ambiguous = observed.duplicated(keys, keep=False)
    unique = observed.loc[~ambiguous]
    hits = scored.merge(unique, on=keys, how="inner", validate="many_to_one")
    old_ts = pd.to_datetime(hits["ts"], format="mixed", utc=True).dt.tz_convert(TZ)
    changed = int(old_ts.ne(hits["verified_ts"]).sum())
    hits["ts"] = hits.pop("verified_ts")
    hits["ts_guess"] = False
    stats = {
        "batch_rows": len(scored),
        "verified_rows": len(hits),
        "unverified_rows": len(scored) - len(hits),
        "changed_timestamps": changed,
        "ambiguous_observed_keys": int(observed.loc[ambiguous, keys].drop_duplicates().shape[0]),
        "symbols": int(hits["symbol"].nunique()),
    }
    return hits, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scored", type=Path)
    parser.add_argument("observations", type=Path, help="保存独立核实的 CSV 或列表页 HTML 的目录")
    parser.add_argument("output", type=Path)
    parser.add_argument("--from-html", action="store_true", help="解析以 股票代码_页码.html 命名的列表快照")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("请使用新输出路径，以保留原始批次")
    try:
        observed = read_observations(args.observations, args.from_html)
    except ValueError as exc:
        parser.error(f"未读到有效观察记录：{exc}")
    verified, summary = recover_times(pd.read_parquet(args.scored), observed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    verified.to_parquet(args.output, index=False)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
