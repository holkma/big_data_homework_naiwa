"""Daily sentiment aggregation (owner: 马泽文 / C).

Contract output `data/processed/daily_sentiment.parquet` (5):
symbol, trade_date, n_posts, sent_mean, sent_wmean, sent_std,
sent_entropy, log_posts, posts_chg5, sent_ma5, sent_diff, is_missing.

Hard rules from the role card:
- zero-post stock-days: n_posts=0, is_missing=True, every other metric NaN
  (never fill 0: 0 would be read as neutral sentiment by the model);
- sent_wmean weights by read_cnt+1, with read_cnt=-1 mapped to weight 0.5;
- posts_chg5 / sent_ma5 use the previous 5 *trading* days from the calendar grid;
- one row per (symbol, trade_date), dates only from the trading calendar;
- keyword pseudo labels are provided only to smoke-test the pipeline before
  D9; formal aggregation reads 卢嘉伟's posts_scored.parquet.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from config import PROCESSED, RAW, TIME_ZONE
from src.clean_posts import make_post_id, parse_count
from src.timeutil import assign_trade_date_vec

OUTPUT_COLUMNS = [
    "symbol", "trade_date", "n_posts", "sent_mean", "sent_wmean", "sent_std",
    "sent_entropy", "log_posts", "posts_chg5", "sent_ma5", "sent_diff",
    "is_missing",
]

# Minimal keyword lexicon for pseudo labels only (NOT the formal classifier).
POSITIVE_WORDS: tuple[str, ...] = (
    "涨停", "利好", "大涨", "上涨", "看涨", "买入", "加仓", "抄底", "突破",
    "反弹", "牛市", "红盘", "盈利", "翻倍", "起飞", "强势", "新高", "拉升",
)
NEGATIVE_WORDS: tuple[str, ...] = (
    "跌停", "利空", "大跌", "下跌", "看跌", "卖出", "割肉", "减仓", "破位",
    "熊市", "绿盘", "亏损", "腰斩", "套牢", "跳水", "砸盘", "新低", "暴跌",
)


def _load_trade_dates(trade_dates) -> pd.DatetimeIndex:
    if isinstance(trade_dates, (str, Path)):
        frame = pd.read_parquet(trade_dates)
        values = frame["trade_date"] if "trade_date" in frame.columns else frame.iloc[:, 0]
        index = pd.DatetimeIndex(pd.to_datetime(values))
    else:
        index = pd.DatetimeIndex(pd.to_datetime(trade_dates))
    if getattr(index, "tz", None) is not None:
        index = index.tz_convert(TIME_ZONE).tz_localize(None)
    index = index.normalize().unique().sort_values()
    if index.hasnans or len(index) == 0:
        raise ValueError("trade_dates is empty or contains NaT")
    return index


def _normalize_dates(series: pd.Series) -> pd.Series:
    dates = pd.to_datetime(series, errors="coerce")
    if getattr(dates.dt, "tz", None) is not None:
        dates = dates.dt.tz_convert(TIME_ZONE).dt.tz_localize(None)
    return dates.dt.normalize()


def _entropy_from_counts(c0: pd.Series, c1: pd.Series, c2: pd.Series) -> pd.Series:
    total = (c0 + c1 + c2).astype(float)
    entropy = pd.Series(0.0, index=total.index)
    for count in (c0, c1, c2):
        p = count.astype(float) / total
        term = p.where(p > 0, 0.0) * np.log(p.where(p > 0, 1.0))
        entropy = entropy - term
    return entropy.where(total > 0, np.nan)


def pseudo_score_posts(posts: pd.DataFrame) -> pd.DataFrame:
    """Rule-based pseudo sentiment labels to smoke-test the pipeline.

    Formal scores must come from 卢嘉伟's posts_scored.parquet.
    """
    required = {"post_id", "symbol", "trade_date", "title"}
    missing = required.difference(posts.columns)
    if missing:
        raise ValueError(f"posts missing columns for pseudo scoring: {sorted(missing)}")
    pos = posts["title"].astype(str).map(lambda t: sum(t.count(w) for w in POSITIVE_WORDS))
    neg = posts["title"].astype(str).map(lambda t: sum(t.count(w) for w in NEGATIVE_WORDS))
    sentiment = np.select([pos > neg, neg > pos], [2, 0], default=1).astype("int8")
    p_pos = np.select([sentiment == 2, sentiment == 0], [0.7, 0.1], default=0.2).astype("float32")
    p_neg = np.select([sentiment == 0, sentiment == 2], [0.7, 0.1], default=0.2).astype("float32")
    p_neu = (1.0 - p_pos - p_neg).astype("float32")
    frame = pd.DataFrame({
        "post_id": posts["post_id"].astype(str).to_numpy(),
        "symbol": posts["symbol"].astype(str).str.zfill(6).to_numpy(),
        "trade_date": _normalize_dates(posts["trade_date"]).to_numpy(),
        "sentiment": sentiment,
        "p_neg": p_neg,
        "p_neu": p_neu,
        "p_pos": p_pos,
        "score": (p_pos - p_neg).astype("float32"),
    })
    return frame


def attach_read_cnt(scored: pd.DataFrame, raw_posts: pd.DataFrame, trade_dates) -> pd.DataFrame:
    """Attach read_cnt to scored posts via post_id reconstructed from raw."""
    frame = scored.copy()
    if "post_id" not in frame.columns:
        raise ValueError("scored posts need post_id to attach read_cnt")
    raw = raw_posts.copy()
    missing = {"symbol", "ts", "title_raw", "author_hash", "read_cnt"}.difference(raw.columns)
    if missing:
        raise ValueError(f"raw posts missing columns: {sorted(missing)}")
    dates = _load_trade_dates(trade_dates)
    raw["ts"] = pd.to_datetime(raw["ts"], errors="coerce")
    if getattr(raw["ts"].dt, "tz", None) is None:
        raw["ts"] = raw["ts"].dt.tz_localize(TIME_ZONE)
    else:
        raw["ts"] = raw["ts"].dt.tz_convert(TIME_ZONE)
    raw["trade_date"] = assign_trade_date_vec(raw["ts"], dates)
    raw = raw[raw["trade_date"].notna()].copy()
    raw["post_id"] = [
        make_post_id(title, td, author)
        for title, td, author in zip(raw["title_raw"], raw["trade_date"], raw["author_hash"])
    ]
    raw["read_cnt"] = raw["read_cnt"].map(parse_count).astype("int32")
    lookup = raw.drop_duplicates("post_id").set_index("post_id")["read_cnt"]
    frame["read_cnt"] = frame["post_id"].astype(str).map(lookup).fillna(-1).astype("int32")
    return frame


def aggregate_daily(
    scored: pd.DataFrame,
    trade_dates,
    *,
    symbols: Iterable[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    raw_posts: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Aggregate post-level sentiment to a complete symbol x trading-day grid."""
    required = {"symbol", "trade_date", "sentiment", "score"}
    missing = required.difference(scored.columns)
    if missing:
        raise ValueError(f"scored posts missing required columns: {sorted(missing)}")
    dates = _load_trade_dates(trade_dates)

    frame = scored.copy()
    frame["symbol"] = frame["symbol"].astype(str).str.strip().str.zfill(6)
    frame["trade_date"] = _normalize_dates(frame["trade_date"])
    frame["sentiment"] = pd.to_numeric(frame["sentiment"], errors="raise").astype("int8")
    if not frame["sentiment"].isin([0, 1, 2]).all():
        raise ValueError("sentiment must be encoded 0=负, 1=中, 2=正")
    frame["score"] = pd.to_numeric(frame["score"], errors="raise").astype("float64")

    if "read_cnt" not in frame.columns:
        if raw_posts is not None:
            frame = attach_read_cnt(frame, raw_posts, dates)
        else:
            frame["read_cnt"] = -1
    frame["read_cnt"] = [parse_count(v) for v in frame["read_cnt"]]
    frame["weight"] = np.where(frame["read_cnt"] >= 0, frame["read_cnt"] + 1.0, 0.5)

    # Target window and symbols.
    target_dates = dates
    if start_date:
        target_dates = target_dates[target_dates >= pd.Timestamp(start_date).normalize()]
    if end_date:
        target_dates = target_dates[target_dates <= pd.Timestamp(end_date).normalize()]
    if len(target_dates) == 0:
        raise ValueError("no trading days inside the requested window")
    if symbols is None:
        symbol_list = sorted(frame["symbol"].unique().tolist())
    else:
        symbol_list = sorted({str(s).strip().zfill(6) for s in symbols})
    if not symbol_list:
        raise ValueError("no symbols to aggregate")

    frame = frame[frame["trade_date"].isin(target_dates) & frame["symbol"].isin(symbol_list)].copy()
    if frame["post_id"].duplicated().any() if "post_id" in frame.columns else False:
        raise ValueError("duplicate post_id in scored posts")

    frame["is_pos"] = frame["sentiment"].eq(2).astype("int8")
    frame["is_neu"] = frame["sentiment"].eq(1).astype("int8")
    frame["is_neg"] = frame["sentiment"].eq(0).astype("int8")
    frame["w_score"] = frame["weight"] * frame["score"]

    grouped = frame.groupby(["symbol", "trade_date"], sort=True)
    agg = grouped.agg(
        n_posts=("sentiment", "size"),
        n_pos=("is_pos", "sum"),
        n_neu=("is_neu", "sum"),
        n_neg=("is_neg", "sum"),
        sum_w=("weight", "sum"),
        w_score=("w_score", "sum"),
        score_std=("score", "std"),
    ).reset_index()
    agg["sent_mean"] = (agg["n_pos"] - agg["n_neg"]) / agg["n_posts"]
    agg["sent_wmean"] = agg["w_score"] / agg["sum_w"]
    agg["sent_std"] = agg["score_std"]
    agg["sent_entropy"] = _entropy_from_counts(agg["n_neg"], agg["n_neu"], agg["n_pos"])
    agg = agg.drop(columns=["n_pos", "n_neu", "n_neg", "sum_w", "w_score", "score_std"])

    grid = pd.MultiIndex.from_product(
        [symbol_list, target_dates], names=["symbol", "trade_date"]
    ).to_frame(index=False)
    out = grid.merge(agg, on=["symbol", "trade_date"], how="left")
    out["n_posts"] = out["n_posts"].fillna(0).astype("int32")
    out["is_missing"] = out["n_posts"].eq(0)
    out = out.sort_values(["symbol", "trade_date"]).reset_index(drop=True)

    # Derived series per symbol, computed on the full trading-day grid.
    out["log_posts"] = np.log1p(out["n_posts"].astype(float))
    prev5 = out.groupby("symbol")["n_posts"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=5).mean()
    )
    chg5 = out["n_posts"] / prev5 - 1.0
    chg5 = chg5.where(prev5 > 0)
    out["posts_chg5"] = chg5
    out["sent_ma5"] = out.groupby("symbol")["sent_mean"].transform(
        lambda s: s.rolling(5, min_periods=5).mean()
    )
    out["sent_diff"] = out.groupby("symbol")["sent_ma5"].diff()

    # Zero-post days: only n_posts=0 and is_missing=True, all else NaN.
    metric_cols = ["sent_mean", "sent_wmean", "sent_std", "sent_entropy",
                   "log_posts", "posts_chg5", "sent_ma5", "sent_diff"]
    out.loc[out["is_missing"], metric_cols] = np.nan

    out = out.loc[:, OUTPUT_COLUMNS].sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    out["n_posts"] = out["n_posts"].astype("int32")
    out["is_missing"] = out["is_missing"].astype(bool)

    # Acceptance invariants.
    if out.duplicated(["symbol", "trade_date"]).any():
        raise AssertionError("duplicate (symbol, trade_date) rows")
    if len(out) != len(symbol_list) * len(target_dates):
        raise AssertionError("grid is not complete")
    if not out["trade_date"].isin(target_dates).all():
        raise AssertionError("non-trading date in output")
    step = out.groupby("symbol")["trade_date"].diff().dropna()
    if (step < pd.Timedelta(0)).any():
        raise AssertionError("negative trading-day difference within a symbol")
    if (out.loc[out["is_missing"], metric_cols].notna().any().any()):
        raise AssertionError("missing days must stay NaN, not zero-filled")
    return out


def aggregate_file(
    scored_path: Path,
    calendar_path: Path,
    out_path: Path,
    *,
    raw_path: Path | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    symbols: Iterable[str] | None = None,
    pseudo: bool = False,
) -> pd.DataFrame:
    dates = _load_trade_dates(calendar_path)
    if pseudo:
        posts = pd.read_parquet(scored_path)
        scored = pseudo_score_posts(posts)
        raw = None
    else:
        scored = pd.read_parquet(scored_path)
        raw = pd.read_parquet(raw_path) if raw_path is not None else None
    result = aggregate_daily(
        scored, dates, symbols=symbols, start_date=start_date, end_date=end_date,
        raw_posts=raw,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(out_path, index=False)
    return result


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate posts to daily sentiment (马泽文/C).")
    parser.add_argument("--scored", type=Path, required=False,
                        help="posts_scored.parquet (D) or posts.parquet when --pseudo is set")
    parser.add_argument("--calendar", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=None,
                        help="posts_raw.parquet to recover read_cnt (needed for formal run)")
    parser.add_argument("--out", type=Path, default=PROCESSED / "daily_sentiment.parquet")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--pseudo", action="store_true",
                        help="use keyword pseudo labels from cleaned posts (smoke test only)")
    args = parser.parse_args(argv)
    if args.pseudo:
        args.scored = args.scored or PROCESSED / "posts.parquet"
        args.out = args.out.with_name("daily_sentiment_pseudo.parquet") if args.out.name == "daily_sentiment.parquet" else args.out
    else:
        args.scored = args.scored or PROCESSED / "posts_scored.parquet"
    result = aggregate_file(
        args.scored, args.calendar, args.out,
        raw_path=args.raw, start_date=args.start, end_date=args.end, pseudo=args.pseudo,
    )
    if args.pseudo:
        print("WARNING: keyword pseudo labels only; formal output waits for posts_scored.parquet")
    missing_rate = result["is_missing"].mean()
    print(f"{len(result)} rows, {result['symbol'].nunique()} symbols, "
          f"is_missing={missing_rate:.2%} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
