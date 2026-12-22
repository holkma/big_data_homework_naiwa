"""回填同批打分表的发布时间，并输出按链接核实的子样本。"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from config import SENT_END, SENT_START, TZ
from src.news import parse_page


def apply_time_manifest(scored_path: Path, manifest_path: Path) -> tuple[pd.DataFrame, dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if hashlib.sha256(scored_path.read_bytes()).hexdigest() != manifest["source_sha256"]:
        raise ValueError("打分表与时间清单的原始批次不一致")
    scores = pd.read_parquet(scored_path)
    updates = pd.DataFrame(manifest["verified_rows"], columns=["row", "timestamp"])
    if (updates.empty or not pd.api.types.is_integer_dtype(updates["row"])
            or updates["row"].duplicated().any() or not updates["row"].between(0, len(scores) - 1).all()):
        raise ValueError("时间清单的原始行号无效")
    hits = scores.iloc[updates["row"].to_numpy()].reset_index(drop=True)
    corrected = pd.to_datetime(updates["timestamp"], unit="s", utc=True).dt.tz_convert(TZ)
    start = pd.Timestamp(SENT_START, tz=TZ)
    end = pd.Timestamp(SENT_END, tz=TZ) + pd.Timedelta(days=1)
    if not (corrected.ge(start) & corrected.lt(end)).all():
        raise ValueError("时间清单包含窗口之外的发布时间")
    before = pd.to_datetime(hits["ts"], format="mixed", utc=True).dt.tz_convert(TZ)
    changed = int(before.ne(corrected).sum())
    hits["ts"] = corrected
    hits["ts_guess"] = False
    return hits, {"batch_rows": len(scores), "verified_rows": len(hits),
                  "unverified_rows": len(scores) - len(hits), "changed_timestamps": changed,
                  "symbols": int(hits["symbol"].nunique())}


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
    parser.add_argument("observations", type=Path, help="核实记录目录或已归档的时间清单")
    parser.add_argument("output", type=Path)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--from-html", action="store_true", help="解析以 股票代码_页码.html 命名的列表快照")
    sources.add_argument("--from-manifest", action="store_true", help="使用带原始批次指纹的时间清单")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("请使用新输出路径，以保留原始批次")
    try:
        if args.from_manifest:
            verified, summary = apply_time_manifest(args.scored, args.observations)
        else:
            observed = read_observations(args.observations, args.from_html)
            verified, summary = recover_times(pd.read_parquet(args.scored), observed)
    except (ValueError, OSError) as exc:
        parser.error(f"未读到有效观察记录：{exc}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    verified.to_parquet(args.output, index=False)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
