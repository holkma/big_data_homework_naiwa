"""Title cleaning for Eastmoney guba posts (owner: 马同学 / C).

Contract
--------
Input : data/raw/posts_raw.parquet (B)
        symbol, ts, title_raw, author_hash, read_cnt, comment_cnt, page, crawl_ts
Output: data/processed/posts.parquet (C -> D)
        post_id, symbol, ts, trade_date, title, title_raw, tokens,
        n_chars, is_ad, is_short

Rules run in the order fixed by the role card:
1 parse time -> 2 numeric normalisation -> 3 window / pinned filter ->
4 dedup -> 5 ad filter -> 6 spam filter -> 7 text normalisation -> 8 jieba tokens.

Removed rows are dropped (ads / spam are not kept in posts.parquet); the
is_ad / is_short columns are retained as False for retained rows so the
column contract holds. No sentiment logic lives here.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import unicodedata
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from config import PROCESSED, RAW, TIME_ZONE

try:  # B's module is the only implementation of the trading-day mapping.
    from src.timeutil import assign_trade_date_vec
except ImportError:  # pragma: no cover - helpful message when run outside repo
    raise SystemExit("src/timeutil.py not found; run from the project root.")


POSTS_COLUMNS = [
    "post_id", "symbol", "ts", "trade_date", "title", "title_raw",
    "tokens", "n_chars", "is_ad", "is_short",
]
LOG_COLUMNS = ["step", "removed", "remaining", "removed_ratio"]

# Custom jieba words required by the role card (plus a few common finance terms).
DEFAULT_DICT_WORDS: tuple[str, ...] = (
    "涨停", "跌停", "涨停板", "跌停板", "利好", "利空", "割肉", "补仓",
    "抄底", "庄家", "洗盘", "牛市", "熊市", "加仓", "减仓", "满仓",
    "空仓", "梭哈", "主力", "散户", "龙头", "打板", "回封", "炸板",
)

# Short but meaningful posts that must not be killed by the length rule.
SHORT_FINANCE_WHITELIST: frozenset[str] = frozenset({
    "涨停", "跌停", "利好", "利空", "割肉", "补仓", "抄底", "加仓",
    "减仓", "满仓", "空仓", "牛市", "熊市", "梭哈", "打板",
})

DEFAULT_STOPWORDS: frozenset[str] = frozenset({
    "的", "了", "吗", "呢", "啊", "吧", "呀", "哦", "嗯", "是", "在", "我",
    "你", "他", "她", "它", "们", "这", "那", "就", "都", "也", "和", "与",
    "及", "或", "但", "而", "被", "把", "给", "对", "到", "从", "为", "以",
    "于", "个", "有", "没", "不", "很", "太", "还", "又", "再", "才", "去",
    "来", "说", "看", "想", "要", "会", "能", "可以", "一个", "这个", "那个",
    "什么", "怎么", "为什么", "自己", "大家", "我们", "你们", "他们", "今天",
    "明天", "昨天", "现在", "已经", "还是", "就是", "不是", "没有", "如果",
    "因为", "所以", "然后", "但是", "而且", "或者", "以及", "一下", "一样",
    "这样", "那样", "时候", "感觉", "觉得", "知道", "分享", "谢谢", "感谢",
    "支持", "路过", "打卡", "学习", "来了", "请问", "新手", "小白", "哈哈",
    "哈哈哈", "呵呵", "嗯嗯", "沙发", "顶", "赞", "吧", "啊", "呢",
})

# Ad keywords / patterns. Matching is done on NFKC + lower-cased text so
# full-width letters and variants such as "V X" are caught as well.
AD_KEYWORDS: tuple[str, ...] = (
    "qq", "扣扣", "企鹅", "微信", "薇信", "v信", "vx", "wx", "加群", "进群",
    "私信", "荐股", "免费带", "带单", "牛股", "必涨", "内幕", "老师带",
    "扫码", "二维码", "公众号", "加我", "联系方式", "直播间", "股票群",
    "交流群", "领取福利", "免费领取",
)
_URL_RE = re.compile(r"(https?://|www\.)", re.IGNORECASE)
_DOMAIN_RE = re.compile(
    r"[a-z0-9][a-z0-9\-]*\.(?:com|cn|net|org|top|xyz|cc|vip|me|info|link)\b",
    re.IGNORECASE,
)
_QQ_RE = re.compile(r"(?:qq|扣扣)\s*[:：]?\s*\d{5,}", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_MENTION_RE = re.compile(r"@[\w\u4e00-\u9fff\-]+")
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F000-\U0001F0FF"
    "\U0000FE0F"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)
_TOKEN_KEEP_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")
_TOKEN_NUMBER_RE = re.compile(r"^[0-9]+$")

_JIEBA_READY = False


def _ensure_jieba():
    global _JIEBA_READY
    import jieba

    if not _JIEBA_READY:
        jieba.setLogLevel(logging.WARNING)
        for word in DEFAULT_DICT_WORDS:
            jieba.add_word(word)
        _JIEBA_READY = True
    return jieba


def _localize_series(series: pd.Series) -> pd.Series:
    """Return a tz-aware Asia/Shanghai datetime series (no NaT surprises)."""
    ts = pd.to_datetime(series, errors="coerce")
    if getattr(ts.dt, "tz", None) is None:
        return ts.dt.tz_localize(TIME_ZONE)
    return ts.dt.tz_convert(TIME_ZONE)


def _parse_relative(value: str, reference: pd.Timestamp) -> pd.Timestamp | pd.NaT:
    """Parse strings such as '今天 14:32', '3小时前', '昨天'."""
    text = unicodedata.normalize("NFKC", value).strip()
    ref = reference
    if pd.isna(ref):
        ref = pd.Timestamp.now(tz=TIME_ZONE)
    elif ref.tzinfo is None:
        ref = ref.tz_localize(TIME_ZONE)
    else:
        ref = ref.tz_convert(TIME_ZONE)

    match = re.fullmatch(r"(今天|昨天|前天)\s*(\d{1,2})[:：](\d{2})?", text)
    if match:
        offset = {"今天": 0, "昨天": 1, "前天": 2}[match.group(1)]
        base = (ref - pd.Timedelta(days=offset)).normalize()
        return base + pd.Timedelta(hours=int(match.group(2)),
                                   minutes=int(match.group(3) or 0))
    match = re.fullmatch(r"(今天|昨天|前天)", text)
    if match:
        offset = {"今天": 0, "昨天": 1, "前天": 2}[match.group(1)]
        return (ref - pd.Timedelta(days=offset)).normalize()

    if text in {"刚刚", "刚才", "现在"}:
        return ref

    match = re.fullmatch(r"(\d+)\s*(秒|分钟|小时|天)前", text)
    if match:
        amount = int(match.group(1))
        unit = {"秒": "s", "分钟": "min", "小时": "h", "天": "D"}[match.group(2)]
        return ref - pd.Timedelta(**{ {"s": "seconds", "min": "minutes",
                                     "h": "hours", "D": "days"}[unit]: amount})

    match = re.fullmatch(r"(\d{1,2})[-/月](\d{1,2})日?\s*(\d{1,2})[:：](\d{2})?", text)
    if match:
        candidate = pd.Timestamp(
            year=ref.year, month=int(match.group(1)), day=int(match.group(2)),
            hour=int(match.group(3)), minute=int(match.group(4) or 0),
        )
        candidate = candidate.tz_localize(TIME_ZONE)
        if candidate > ref + pd.Timedelta(days=1):
            candidate = candidate.replace(year=ref.year - 1)
        return candidate

    parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed):
        return pd.NaT
    parsed = pd.Timestamp(parsed)
    if parsed.tzinfo is None:
        return parsed.tz_localize(TIME_ZONE)
    return parsed.tz_convert(TIME_ZONE)


def parse_publish_times(series: pd.Series, reference: pd.Series | None = None) -> pd.Series:
    """Step 1: parse publication times into Asia/Shanghai datetimes."""
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        return series.dt.tz_convert(TIME_ZONE)
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.dt.tz_localize(TIME_ZONE)
    refs = reference if reference is not None else pd.Series(pd.NaT, index=series.index)
    refs = pd.to_datetime(refs, errors="coerce")
    values = []
    for value, ref in zip(series, refs):
        if isinstance(value, (pd.Timestamp,)) or hasattr(value, "to_pydatetime"):
            ts = pd.Timestamp(value)
            if ts is pd.NaT or pd.isna(ts):
                values.append(pd.NaT)
            elif ts.tzinfo is None:
                values.append(ts.tz_localize(TIME_ZONE))
            else:
                values.append(ts.tz_convert(TIME_ZONE))
            continue
        if value is None or (isinstance(value, float) and np.isnan(value)):
            values.append(pd.NaT)
            continue
        text = str(value).strip()
        if not text or text.lower() in {"nan", "nat", "none", "null"}:
            values.append(pd.NaT)
            continue
        parsed = _parse_relative(text, ref)
        values.append(parsed)
    return pd.Series(pd.to_datetime(values), index=series.index, name=series.name)


def parse_count(value) -> int:
    """Step 2: '1.2万' -> 12000, '3,400' -> 3400, missing -> -1."""
    if value is None:
        return -1
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return -1 if np.isnan(value) else int(value)
    text = unicodedata.normalize("NFKC", str(value)).strip().replace(",", "")
    if not text or text.lower() in {"nan", "none", "null", "-", "--"}:
        return -1
    multiplier = 1.0
    if text.endswith(("万", "w", "W")):
        multiplier, text = 10000.0, text[:-1]
    elif text.endswith(("千", "k", "K")):
        multiplier, text = 1000.0, text[:-1]
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return -1
    number = float(match.group())
    return int(round(number * multiplier))


def normalize_text(raw: str) -> str:
    """Full/half width, emoji, URL, @mention and whitespace normalisation."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    text = unicodedata.normalize("NFKC", str(raw))
    text = _EMOJI_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _DOMAIN_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = text.replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_ad_text(text_norm: str) -> bool:
    """Ad rule applied to an NFKC-normalised title."""
    lowered = text_norm.lower()
    if any(keyword in lowered for keyword in AD_KEYWORDS):
        return True
    if _URL_RE.search(lowered) or _DOMAIN_RE.search(lowered):
        return True
    if _QQ_RE.search(lowered) or _PHONE_RE.search(lowered):
        return True
    return False


def tokenize(text: str, stopwords: frozenset[str] | set[str] = DEFAULT_STOPWORDS) -> list[str]:
    """Jieba cut, drop stopwords, punctuation and bare numbers."""
    jieba = _ensure_jieba()
    tokens = []
    for token in jieba.lcut(text):
        token = token.strip()
        if not token or token in stopwords:
            continue
        if not _TOKEN_KEEP_RE.search(token):
            continue
        if _TOKEN_NUMBER_RE.fullmatch(token):
            continue
        tokens.append(token)
    return tokens


def make_post_id(title_raw: str, trade_date, author_hash: str | None) -> str:
    """md5(title + trade_date + author_hash); the contract's dedup key."""
    day = pd.Timestamp(trade_date).strftime("%Y-%m-%d")
    author = "" if author_hash is None or (isinstance(author_hash, float) and np.isnan(author_hash)) else str(author_hash)
    payload = f"{str(title_raw).strip()}|{day}|{author}"
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def _load_trade_dates(trade_dates) -> pd.DatetimeIndex:
    if isinstance(trade_dates, (str, Path)):
        frame = pd.read_parquet(trade_dates)
        if "trade_date" in frame.columns:
            values = frame["trade_date"]
        else:
            values = frame.iloc[:, 0]
        index = pd.DatetimeIndex(pd.to_datetime(values))
    else:
        index = pd.DatetimeIndex(pd.to_datetime(trade_dates))
    if getattr(index, "tz", None) is not None:
        index = index.tz_convert(TIME_ZONE).tz_localize(None)
    index = index.normalize().unique().sort_values()
    if index.hasnans or len(index) == 0:
        raise ValueError("trade_dates is empty or contains NaT")
    return index


def _load_stopwords(stopwords: Iterable[str] | str | Path | None) -> frozenset[str]:
    if stopwords is None:
        return DEFAULT_STOPWORDS
    if isinstance(stopwords, (str, Path)):
        path = Path(stopwords)
        return frozenset(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return frozenset(stopwords)


def _log_row(step: str, removed: int, remaining: int, original: int) -> dict:
    return {
        "step": step,
        "removed": int(removed),
        "remaining": int(remaining),
        "removed_ratio": (removed / original) if original else 0.0,
    }


def profile_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Unit 2 health check: rows, columns, span, missing, duplicates, dtypes."""
    rows = []
    n_rows, n_cols = df.shape
    rows.append({"指标": "行", "值": f"{n_rows:,}"})
    rows.append({"指标": "列", "值": f"{n_cols}（{', '.join(map(str, df.columns))}）"})
    if "ts" in df.columns and n_rows:
        ts = pd.to_datetime(df["ts"], errors="coerce")
        rows.append({"指标": "时间跨度", "值": f"{ts.min()} ~ {ts.max()}"})
    missing_cells = int(df.isna().sum().sum())
    missing_rate = missing_cells / (n_rows * n_cols) if n_rows and n_cols else 0.0
    rows.append({"指标": "缺失（单元格）", "值": f"{missing_cells}（{missing_rate:.2%}）"})
    rows.append({
        "指标": "缺失（按列）",
        "值": "；".join(f"{col}={df[col].isna().mean():.2%}" for col in df.columns if df[col].isna().any()) or "无",
    })
    key_candidates = [col for col in ("symbol", "ts", "title_raw", "author_hash", "page") if col in df.columns]
    dup_key = int(df.duplicated(subset=key_candidates).sum()) if key_candidates else int(df.duplicated().sum())
    dup_full = int(df.duplicated().sum())
    rows.append({"指标": "重复行", "值": f"全列重复={dup_full}；业务键重复={dup_key}"})
    rows.append({
        "指标": "类型",
        "值": "；".join(f"{col}:{dtype}" for col, dtype in df.dtypes.items()),
    })
    return pd.DataFrame(rows)


def clean_posts(
    raw: pd.DataFrame,
    trade_dates,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    min_chars: int = 4,
    min_tokens: int = 2,
    stopwords: Iterable[str] | str | Path | None = None,
    return_samples: bool = False,
):
    """Run steps 1-8 and return (posts, clean_log[, rule_samples])."""
    dates = _load_trade_dates(trade_dates)
    stops = _load_stopwords(stopwords)
    original = len(raw)
    work = raw.copy().reset_index(drop=True)
    log: list[dict] = [_log_row("原始", 0, original, original)]

    required = {"symbol", "ts", "title_raw"}
    missing_cols = required.difference(work.columns)
    if missing_cols:
        raise ValueError(f"raw posts missing required columns: {sorted(missing_cols)}")
    for optional, default in (("author_hash", None), ("read_cnt", -1),
                              ("comment_cnt", -1), ("page", 1), ("crawl_ts", pd.NaT)):
        if optional not in work.columns:
            work[optional] = default

    def drop_and_log(step: str, mask_drop: pd.Series, samples: dict | None = None,
                     sample_titles: Iterable | None = None):
        nonlocal work
        mask_drop = mask_drop.fillna(False).to_numpy(dtype=bool)
        removed = int(mask_drop.sum())
        if removed and samples is not None and sample_titles is not None:
            samples.setdefault(step, list(sample_titles)[:3])
        work = work.loc[~mask_drop].reset_index(drop=True)
        log.append(_log_row(step, removed, len(work), original))

    samples: dict[str, list] = {}

    # Step 1: parse timestamps, drop missing time / title.
    work["ts"] = parse_publish_times(work["ts"], work.get("crawl_ts"))
    work["crawl_ts"] = parse_publish_times(work["crawl_ts"])
    title_empty = work["title_raw"].isna() | (work["title_raw"].astype(str).str.strip() == "")
    bad_time = work["ts"].isna()
    drop_mask = bad_time | title_empty
    if drop_mask.any():
        samples["1 时间解析"] = work.loc[drop_mask, "title_raw"].astype(str).tolist()[:3]
    drop_and_log("1 时间解析", drop_mask)

    # Step 2: numeric normalisation (read_cnt / comment_cnt / page).
    work["read_cnt"] = work["read_cnt"].map(parse_count).astype("int32")
    work["comment_cnt"] = work["comment_cnt"].map(parse_count).astype("int32")
    work["page"] = pd.to_numeric(work["page"], errors="coerce").fillna(1).astype("int16")
    log.append(_log_row("2 数值归一", 0, len(work), original))

    # Step 3: window filter + pinned (older-than-window) posts + calendar mapping.
    work["symbol"] = work["symbol"].astype(str).str.strip().str.zfill(6)
    start = pd.Timestamp(start_date).tz_localize(TIME_ZONE) if start_date else None
    if start is not None:
        start = start.normalize()
    end = pd.Timestamp(end_date).tz_localize(TIME_ZONE) + pd.Timedelta(days=1) if end_date else None
    out_of_window = pd.Series(False, index=work.index)
    if start is not None:
        out_of_window |= work["ts"] < start
    if end is not None:
        out_of_window |= work["ts"] >= end
    work["trade_date"] = assign_trade_date_vec(work["ts"], dates)
    no_trade_date = work["trade_date"].isna()
    td = work["trade_date"]
    if start is not None:
        out_of_window |= td < pd.Timestamp(start_date).normalize()
    if end is not None:
        out_of_window |= td >= pd.Timestamp(end_date).normalize() + pd.Timedelta(days=1)
    drop_mask = out_of_window | no_trade_date
    if drop_mask.any():
        samples["3 窗过滤+置顶"] = work.loc[drop_mask, "title_raw"].astype(str).tolist()[:3]
    drop_and_log("3 窗过滤+置顶", drop_mask)

    # Step 4: dedup md5(title + trade_date + author_hash), keep earliest.
    work["post_id"] = [
        make_post_id(title, td, author)
        for title, td, author in zip(work["title_raw"], work["trade_date"], work["author_hash"])
    ]
    order = work.sort_values(["ts", "post_id"], kind="mergesort").index
    dup_mask = pd.Series(False, index=work.index)
    dup_mask.loc[order] = work.loc[order, "post_id"].duplicated(keep="first").to_numpy()
    if dup_mask.any():
        samples["4 去重"] = work.loc[dup_mask, "title_raw"].astype(str).tolist()[:3]
    drop_and_log("4 去重", dup_mask)

    # Step 5: ads (matcher sees NFKC + lower-cased text).
    work["_norm"] = work["title_raw"].map(normalize_text)
    ad_mask = work["_norm"].map(is_ad_text)
    if ad_mask.any():
        samples["5 广告"] = work.loc[ad_mask, "title_raw"].astype(str).tolist()[:3]
    drop_and_log("5 广告", ad_mask)

    # Step 6: spam: raw length < 4 or <2 content words after stopwords.
    norm_len = work["_norm"].str.replace(" ", "", regex=False).str.len()
    is_whitelist = work["_norm"].isin(SHORT_FINANCE_WHITELIST)
    pre_tokens = work["_norm"].map(lambda text: tokenize(text, stops))
    short_len = norm_len < min_chars
    too_few_words = pre_tokens.map(len) < min_tokens
    spam_mask = (short_len | too_few_words) & ~is_whitelist
    if spam_mask.any():
        samples["6 灌水"] = work.loc[spam_mask, "title_raw"].astype(str).tolist()[:3]
    drop_and_log("6 灌水", spam_mask)

    # Step 7: final text normalisation (idempotent; should drop 0 rows).
    work["title"] = work["_norm"]
    empty_norm = work["title"].str.len() == 0
    if empty_norm.any():
        samples["7 文本归一"] = work.loc[empty_norm, "title_raw"].astype(str).tolist()[:3]
    drop_and_log("7 文本归一", empty_norm)

    # Step 8: final tokens.
    work["tokens_list"] = work["title"].map(lambda text: tokenize(text, stops))
    no_tokens = work["tokens_list"].map(len) == 0
    if no_tokens.any():
        samples["8 分词"] = work.loc[no_tokens, "title_raw"].astype(str).tolist()[:3]
    drop_and_log("8 分词", no_tokens)

    work["tokens"] = work["tokens_list"].map(" ".join)
    work["n_chars"] = work["title"].str.replace(" ", "", regex=False).str.len().astype("int16")
    work["title_raw"] = work["title_raw"].astype(str)
    work["is_ad"] = False
    work["is_short"] = False
    work["post_id"] = work["post_id"].astype(str)
    work["symbol"] = work["symbol"].astype(str)
    work["ts"] = work["ts"].astype("datetime64[ns, Asia/Shanghai]")
    work["trade_date"] = pd.to_datetime(work["trade_date"]).dt.normalize().astype("datetime64[ns]")

    posts = work.loc[:, POSTS_COLUMNS].sort_values(["symbol", "trade_date", "ts", "post_id"]).reset_index(drop=True)
    clean_log = pd.DataFrame(log, columns=LOG_COLUMNS)

    # Acceptance invariants.
    if int(clean_log["removed"].sum()) + len(posts) != original:
        raise AssertionError("clean log does not reconcile with original row count")
    if int(clean_log["remaining"].iloc[-1]) != len(posts):
        raise AssertionError("clean log remaining rows mismatch")
    if posts["ts"].isna().any():
        raise AssertionError("posts.ts contains NaT")
    if not posts["trade_date"].isin(dates).all():
        raise AssertionError("posts.trade_date contains non-trading dates")
    if posts["post_id"].duplicated().any():
        raise AssertionError("post_id is not unique after dedup")
    if (posts["title"].str.strip() == "").any():
        raise AssertionError("empty title after cleaning")
    if (posts["tokens"].str.strip() == "").any():
        raise AssertionError("empty tokens after cleaning")
    if posts["is_ad"].any() or posts["is_short"].any():
        raise AssertionError("removed rows should not remain flagged")

    if return_samples:
        sample_rows = [
            {"step": step, "sample_title": title}
            for step, titles in samples.items()
            for title in titles
        ]
        return posts, clean_log, pd.DataFrame(sample_rows, columns=["step", "sample_title"])
    return posts, clean_log


def clean_file(
    raw_path: Path,
    calendar_path: Path,
    out_path: Path,
    log_path: Path | None = None,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    samples_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_parquet(raw_path)
    dates = _load_trade_dates(calendar_path)
    result = clean_posts(raw, dates, start_date=start_date, end_date=end_date, return_samples=True)
    posts, log, samples = result
    out_path.parent.mkdir(parents=True, exist_ok=True)
    posts.to_parquet(out_path, index=False)
    log_path = log_path or out_path.with_name("clean_log.csv")
    log.to_csv(log_path, index=False, encoding="utf-8-sig")
    if samples_path is not None:
        samples_path.parent.mkdir(parents=True, exist_ok=True)
        samples.to_csv(samples_path, index=False, encoding="utf-8-sig")
    return posts, log


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean guba post titles (马同学/C).")
    parser.add_argument("--raw", type=Path, default=RAW / "posts_raw.parquet")
    parser.add_argument("--calendar", type=Path, required=True,
                        help="parquet with a trade_date column, e.g. data/d2/trade_calendar.parquet")
    parser.add_argument("--out", type=Path, default=PROCESSED / "posts.parquet")
    parser.add_argument("--log", type=Path, default=PROCESSED / "clean_log.csv")
    parser.add_argument("--samples", type=Path, default=PROCESSED / "clean_rule_samples.csv")
    parser.add_argument("--start", default=None, help="YYYY-MM-DD, inclusive natural day")
    parser.add_argument("--end", default=None, help="YYYY-MM-DD, inclusive natural day")
    args = parser.parse_args(argv)
    posts, log = clean_file(
        args.raw, args.calendar, args.out, args.log,
        start_date=args.start, end_date=args.end, samples_path=args.samples,
    )
    print(log.to_string(index=False, formatters={"removed_ratio": "{:.1%}".format}))
    print(f"posts.parquet: {len(posts)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
