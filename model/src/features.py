# -*- coding: utf-8 -*-
"""面板合并 + 特征 + 标签 + 泄漏自检（这是全项目最容易出错的地方）。

用法（在 model/ 目录下）：
    python -m src.features              # 用真实数据构建面板
    python -m src.features --demo       # 用假数据自检，验证「泄漏检查器」本身有效
    python -m src.features --demo --plant-leak   # 故意埋一个未来函数，看它能不能抓到

产物：
    data/processed/panel.parquet

三条铁律：
1. t 日的特征只能用 trade_date ≤ t 的信息；标签用 t+1 的价格。
2. 任何 rolling 之后必须 shift(1)，否则包含当日收盘 → 偷看明天。
3. 检查器自己也要被检查：--demo --plant-leak 必须报错，否则检查器是假的。
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from config import (
    DATA_PROC,
    DATA_RAW,
    LABEL_DOWN_THRESHOLD,
    LABEL_UP_THRESHOLD,
    SENT_END,
    SENT_START,
    TZ,
)

PANEL_OUT = DATA_PROC / "panel.parquet"

# 允许进入模型的特征（白名单，新增特征必须加到这里）
FEATURE_COLS = [
    # 情绪层（来自新闻，只有近 4 周）
    "sent_mean", "sent_wmean", "sent_std", "sent_entropy",
    "log_posts", "posts_chg5", "sent_ma5", "sent_diff",
    # 事件层（来自公告，覆盖 8 个月，是长窗口的情绪来源）
    "ann_net", "ann_cnt",
    # 情绪代理（千股千评）
    "inst_part",
    # 量价层
    "ret_5", "ret_20", "turnover", "amp", "vol_ratio",
]

# 绝对不许出现在特征里的列（出现即泄漏）
LEAK_BLACKLIST = ["y_next", "y_next5", "close", "open", "high", "low",
                  "ret_1_fwd", "ret_5_fwd", "pct_chg"]


# ---------------------------------------------------------------- 读数据
def _read(stem, base=DATA_PROC):
    for ext in (".parquet", ".csv"):
        p = base / f"{stem}{ext}"
        if p.exists():
            if ext == ".parquet":
                return pd.read_parquet(p)
            return pd.read_csv(p, dtype={"symbol": str})
    return None


def norm_symbol(df: pd.DataFrame) -> pd.DataFrame:
    """股票代码统一成 6 位字符串。CSV 往返会把 000001 变成 1，必须先归一再合并。"""
    if df is None or "symbol" not in df.columns:
        return df
    out = df.copy()
    out["symbol"] = out["symbol"].astype(str).str.strip().str.zfill(6)
    return out


def load_inputs():
    posts = _read("posts_scored", DATA_PROC)
    if posts is None:
        posts = _read("news_raw", DATA_RAW)
    bars = _read("bars")
    comment = _read("comment_panel")
    ann = _read("announcements_events", DATA_RAW)
    if ann is None:
        ann = _read("announcements_raw", DATA_RAW)
    if posts is None or bars is None:
        raise SystemExit(
            "缺数据：需要 data/processed/posts_scored.parquet（或 news_raw）"
            " 与 data/processed/bars.parquet"
        )
    return posts, bars, comment, ann


# ---------------------------------------------------------------- 情绪聚合
def aggregate_sentiment(posts: pd.DataFrame, trade_dates=None) -> pd.DataFrame:
    """帖子级 → (symbol, trade_date) 日度情绪指数。

    trade_dates 给定时，帖子时间会按 15:00 规则吸附到交易日——
    否则周末/节假日的新闻会落在一个没有行情的日期上，合并时被丢掉。
    """
    df = posts.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(TZ)

    if trade_dates is not None and len(trade_dates) > 0:
        from src.timeutil import assign_trade_date_vec

        cal = pd.DatetimeIndex(sorted(pd.to_datetime(trade_dates).unique()))
        df["trade_date"] = assign_trade_date_vec(df["ts"], cal).dt.normalize()
        df = df.dropna(subset=["trade_date"])
    else:
        df["trade_date"] = df["ts"].dt.tz_localize(None).dt.normalize()

    if "score" not in df.columns:
        # 没有模型分时，用 sentiment 编码兜底（0负/1中/2正 → -1/0/+1）
        df["score"] = df["sentiment"].map({0: -1.0, 1: 0.0, 2: 1.0})
        df["sentiment"] = df["sentiment"].astype(int)
    if "read_cnt" not in df.columns:
        df["read_cnt"] = -1

    g = df.groupby(["symbol", "trade_date"], observed=True)
    out = pd.DataFrame(
        {
            "n_posts": g.size(),
            "sent_mean": g["score"].mean(),
            "sent_std": g["score"].std(),
        }
    ).reset_index()

    # 加权情绪：以阅读数+1 为权重，无阅读数时权重退化为 1
    w = df["read_cnt"].clip(lower=-1) + 1
    df["_w"] = np.where(w > 0, w, 1.0)
    df["_ws"] = df["_w"] * df["score"]
    gw = df.groupby(["symbol", "trade_date"], observed=True)[["_w", "_ws"]].sum()
    out = out.merge(gw.reset_index(), on=["symbol", "trade_date"], how="left")
    out["sent_wmean"] = out["_ws"] / out["_w"]

    # 分歧熵：三类占比的香农熵
    def entropy(s: pd.Series) -> float:
        p = s.value_counts(normalize=True).values
        return float(-(p * np.log(p + 1e-12)).sum())

    ent = g["sentiment"].apply(entropy).rename("sent_entropy").reset_index()
    out = out.merge(ent, on=["symbol", "trade_date"], how="left")

    out["log_posts"] = np.log1p(out["n_posts"])

    # 逐股票做时序派生，全部 shift(1) 之后再参与预测
    out = out.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    by = out.groupby("symbol", observed=True)

    out["posts_chg5"] = by["n_posts"].transform(
        lambda s: s / s.shift(1).rolling(5, min_periods=3).mean() - 1
    )
    out["sent_ma5"] = by["sent_mean"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=3).mean()
    )
    out["sent_diff"] = by["sent_mean"].transform(lambda s: s.diff())

    out = out.drop(columns=[c for c in ("_w", "_ws") if c in out.columns])
    out["is_missing"] = False
    return out


# ---------------------------------------------------------------- 标签
def build_labels(bars: pd.DataFrame) -> pd.DataFrame:
    """用 t+1 收盘价构造三分类标签。0=跌 1=平 2=涨。"""
    b = bars.copy()
    b["trade_date"] = pd.to_datetime(b["trade_date"])
    b = b.sort_values(["symbol", "trade_date"]).reset_index(drop=True)

    by = b.groupby("symbol", observed=True)
    # 注意命名：带 _fwd 的是「未来收益」，只能用来造标签，绝不能进特征
    b["ret_1_fwd"] = by["close"].transform(lambda s: s.shift(-1) / s - 1)
    b["ret_5_fwd"] = by["close"].transform(lambda s: s.shift(-5) / s - 1)

    b["y_next"] = pd.array(
        np.select(
            [b["ret_1_fwd"] > LABEL_UP_THRESHOLD, b["ret_1_fwd"] < LABEL_DOWN_THRESHOLD],
            [2, 0],
            default=1,
        ),
        dtype=pd.Int64Dtype(),
    )
    b["y_next5"] = pd.array(
        np.select(
            [b["ret_5_fwd"] > LABEL_UP_THRESHOLD, b["ret_5_fwd"] < LABEL_DOWN_THRESHOLD],
            [2, 0],
            default=1,
        ),
        dtype=pd.Int64Dtype(),
    )

    b.loc[b["ret_1_fwd"].isna(), "y_next"] = pd.NA
    b.loc[b["ret_5_fwd"].isna(), "y_next5"] = pd.NA
    return b


# ---------------------------------------------------------------- 特征
def make_price_features(b: pd.DataFrame) -> pd.DataFrame:
    """量价特征：全部只用 ≤t 的信息（当日收盘可得）。"""
    out = b.copy()
    by = out.groupby("symbol", observed=True)

    out["ret_1_past"] = by["close"].transform(lambda s: s / s.shift(1) - 1)
    out["ret_5"] = by["close"].transform(lambda s: s / s.shift(5) - 1)
    out["ret_20"] = by["close"].transform(lambda s: s / s.shift(20) - 1)
    out["amp"] = (out["high"] - out["low"]) / out["close"]
    out["vol_ratio"] = by["volume"].transform(
        lambda s: s / s.shift(1).rolling(5, min_periods=3).mean()
    )
    if "turnover" not in out.columns:
        out["turnover"] = np.nan
    return out


def aggregate_announcements(ann: pd.DataFrame, trade_dates) -> pd.DataFrame:
    """公告事件 → (symbol, trade_date) 的日度事件情绪。

    公告覆盖 8 个月，是长窗口里唯一的「文本情绪」来源（新闻只有 4 周）。
    时间归属：公告时间戳多为 00:00（只有日期），按 A 股惯例视为盘后发布，
    因此归到**公告日期的下一个交易日**，避免用到当日不可得的信息。
    """
    if ann is None or ann.empty:
        return pd.DataFrame()

    # 先核对公司名：巨潮 searchkey 是模糊搜索，会混入别家公司的公告（实测约 18%）
    from src.announce import filter_matched

    ann = filter_matched(ann)
    if ann is None or ann.empty:
        return pd.DataFrame()

    if "event_dir" not in ann.columns:
        # 没跑过 --tag 也能用：就地打标
        try:
            from src.announce import tag_events

            ann = tag_events(ann)
        except Exception as e:                   # noqa: BLE001
            print(f"  [warn] 公告打标失败，跳过事件特征：{e}")
            return pd.DataFrame()

    a = ann.copy()
    a["ts"] = pd.to_datetime(a["ts"], utc=True).dt.tz_convert(TZ).dt.tz_localize(None)
    a["_target"] = a["ts"].dt.normalize() + pd.Timedelta(days=1)

    cal = np.array(sorted(pd.to_datetime(trade_dates).unique()), dtype="datetime64[ns]")
    idx = np.searchsorted(cal, a["_target"].values.astype("datetime64[ns]"), side="left")
    ok = idx < len(cal)
    a = a[ok].copy()
    a["trade_date"] = pd.to_datetime(cal[idx[ok]])
    a["symbol"] = a["symbol"].astype(str).str.zfill(6)

    g = a.groupby(["symbol", "trade_date"], observed=True)["event_dir"]
    out = g.agg(
        ann_cnt="size",
        ann_good=lambda s: int((s > 0).sum()),
        ann_bad=lambda s: int((s < 0).sum()),
        ann_net="sum",
    ).reset_index()
    return out


def build_panel(posts, bars, comment, ann=None) -> pd.DataFrame:
    posts, bars, comment = norm_symbol(posts), norm_symbol(bars), norm_symbol(comment)
    lab = build_labels(bars)
    feat = make_price_features(lab)
    sent = aggregate_sentiment(posts, feat["trade_date"].unique())

    panel = feat.merge(sent, on=["symbol", "trade_date"], how="left")

    if ann is not None and not ann.empty:
        ev = aggregate_announcements(ann, feat["trade_date"].unique())
        if not ev.empty:
            panel = panel.merge(ev, on=["symbol", "trade_date"], how="left")
            # 公告稀疏：当天没有公告就是 0，这是真实含义，不是缺失
            for c in ("ann_cnt", "ann_good", "ann_bad", "ann_net"):
                panel[c] = panel[c].fillna(0)

    if comment is not None and not comment.empty:
        c = comment.copy()
        c["trade_date"] = pd.to_datetime(c["trade_date"])
        panel = panel.merge(c[["symbol", "trade_date", "inst_part"]],
                            on=["symbol", "trade_date"], how="left")

    # 没有新闻的日子：标记缺失，绝不填 0
    panel["is_missing"] = panel["n_posts"].isna()
    panel["n_posts"] = panel["n_posts"].fillna(0)

    panel = panel.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    return panel


# ---------------------------------------------------------------- 泄漏自检
def check_no_leakage(panel: pd.DataFrame, verbose: bool = True) -> list[str]:
    """结构性检查：重复、排序、黑名单列、与标签的相关性。返回问题列表。"""
    problems = []

    dup = panel.duplicated(subset=["symbol", "trade_date"]).sum()
    if dup:
        problems.append(f"(symbol, trade_date) 有 {dup} 条重复")

    for sym, g in panel.groupby("symbol", observed=True):
        if not g["trade_date"].is_monotonic_increasing:
            problems.append(f"{sym} 的 trade_date 未按升序排列")
            break

    bad = [c for c in LEAK_BLACKLIST if c in FEATURE_COLS]
    if bad:
        problems.append(f"特征白名单里混入了黑名单列：{bad}")

    present = [c for c in FEATURE_COLS if c in panel.columns]
    if not present:
        problems.append("面板里一个特征列都没有，检查列名")

    y = panel["y_next"].astype("float64")
    for c in present:
        s = pd.to_numeric(panel[c], errors="coerce")
        if s.notna().sum() < 50:
            continue
        corr = abs(s.corr(y))
        if corr > 0.9:
            problems.append(f"特征 {c} 与 y_next 相关系数 {corr:.3f} > 0.9，疑似泄漏")

    # 更强的检查：与「未来收益」本身的相关系数。正常特征不该超过 0.5
    if "ret_1_fwd" in panel.columns:
        fwd = pd.to_numeric(panel["ret_1_fwd"], errors="coerce")
        for c in present:
            s = pd.to_numeric(panel[c], errors="coerce")
            if s.notna().sum() < 50:
                continue
            corr = abs(s.corr(fwd))
            if corr > 0.5:
                problems.append(
                    f"特征 {c} 与未来收益 ret_1_fwd 相关系数 {corr:.3f} > 0.5，几乎肯定是未来函数"
                )

    if verbose:
        print("泄漏自检：", "通过 ✅" if not problems else f"发现 {len(problems)} 个问题 ❌")
        for p in problems:
            print("  -", p)
    return problems


def check_causality(bars, posts, comment, ann=None, cuts: int = 3, verbose: bool = True) -> list[str]:
    """最强检查：把数据截断到 t，重算特征，看 t 那一行会不会变。

    会变 = 特征用到了 t 之后的信息 = 未来函数。
    """
    problems = []
    full = build_panel(posts, bars, comment, ann)
    if full.empty:
        return ["面板为空，跳过因果检查"]

    dates = sorted(full["trade_date"].dropna().unique())
    if len(dates) < 30:
        if verbose:
            print("因果自检：样本不足 30 天，跳过")
        return []
    news_days = full.loc[full["sent_mean"].notna(), "trade_date"].unique()
    picks = [dates[int(len(dates) * r)] for r in (0.4, 0.6, 0.8)]
    if len(news_days):
        picks[-1] = sorted(news_days)[len(news_days) // 2]

    for cut in picks[:cuts]:
        b2 = bars[pd.to_datetime(bars["trade_date"]) <= cut]
        cutoff = pd.Timestamp(cut, tz=TZ) + pd.Timedelta(hours=15)
        p2 = posts[pd.to_datetime(posts["ts"], utc=True) < cutoff]
        a2 = None
        if ann is not None and not ann.empty:
            a2 = ann[pd.to_datetime(ann["ts"], utc=True) < cutoff.normalize()]
        truncated = build_panel(p2, b2, comment, a2)

        cols = [c for c in FEATURE_COLS if c in truncated.columns and c in full.columns]
        a = truncated[truncated["trade_date"] == pd.Timestamp(cut)][["symbol"] + cols]
        b = full[full["trade_date"] == pd.Timestamp(cut)][["symbol"] + cols]
        m = a.merge(b, on="symbol", suffixes=("_trunc", "_full"))
        for c in cols:
            truncated_value = m[f"{c}_trunc"]
            full_value = m[f"{c}_full"]
            if (truncated_value.isna() != full_value.isna()).any() or ((truncated_value - full_value).abs() > 1e-8).any():
                problems.append(f"{pd.Timestamp(cut).date()} 的 {c} 在截断后发生变化 → 用了未来信息")
                break

    if verbose:
        print("因果自检：", "通过 ✅" if not problems else f"发现 {len(problems)} 个问题 ❌")
        for p in problems:
            print("  -", p)
    return problems


# ---------------------------------------------------------------- 演示数据
def _demo_data(n_sym: int = 4, n_day: int = 120, seed: int = 42):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-06-01", periods=n_day)
    bars, posts = [], []

    for i in range(n_sym):
        sym = f"60000{i}"
        price = 10.0
        for d in dates:
            price *= 1 + rng.normal(0, 0.02)
            bars.append({
                "symbol": sym, "trade_date": d,
                "open": price * (1 + rng.normal(0, 0.005)),
                "high": price * 1.01, "low": price * 0.99,
                "close": price, "volume": abs(rng.normal(1e6, 2e5)),
                "turnover": abs(rng.normal(1.5, 0.5)),
            })
        for d in dates:
            for _ in range(rng.integers(1, 6)):
                posts.append({
                    "symbol": sym,
                    "ts": d + pd.Timedelta(hours=int(rng.integers(9, 16))),
                    "title_raw": "假标题", "sentiment": int(rng.integers(0, 3)),
                    "score": float(rng.normal(0, 0.5)), "read_cnt": int(rng.integers(0, 500)),
                })

    return pd.DataFrame(posts), pd.DataFrame(bars), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="用假数据自检")
    ap.add_argument("--plant-leak", action="store_true", help="故意埋一个未来函数")
    args = ap.parse_args()

    if args.demo:
        posts, bars, comment = _demo_data()
        ann = None
        print(f"演示数据：{len(posts)} 帖 / {len(bars)} 行行情\n")
    else:
        posts, bars, comment, ann = load_inputs()
        print(f"真实数据：{len(posts)} 帖 / {len(bars)} 行行情"
              f" / {0 if ann is None else len(ann)} 条公告\n")

    panel = build_panel(posts, bars, comment, ann)
    print(f"面板：{len(panel):,} 行 × {len(panel.columns)} 列，"
          f"{panel['symbol'].nunique()} 只股票，"
          f"{panel['trade_date'].min().date()} ~ {panel['trade_date'].max().date()}")
    print(f"标签分布：{panel['y_next'].value_counts(dropna=False).to_dict()}")
    for c in ("sent_mean", "ann_net", "inst_part", "turnover"):
        if c in panel.columns:
            print(f"  {c} 非空率：{panel[c].notna().mean():.1%}")

    if args.plant_leak:
        print("\n>>> 故意埋一个未来函数：把 t+1 的收益当特征 ret_5")
        panel["ret_5"] = pd.to_numeric(panel["ret_1_fwd"], errors="coerce")

    problems = check_no_leakage(panel) + check_causality(bars, posts, comment, ann)
    if problems:
        raise SystemExit("特征泄漏自检未通过")

    if args.demo:
        print("\n（演示模式，不写文件）")
        return

    try:
        panel.to_parquet(PANEL_OUT, index=False)
        print(f"\n已保存：{PANEL_OUT}")
    except Exception as e:                       # noqa: BLE001
        alt = PANEL_OUT.with_suffix(".csv")
        panel.to_csv(alt, index=False, encoding="utf-8-sig")
        print(f"\n[warn] parquet 失败（{type(e).__name__}），改存 {alt}")


if __name__ == "__main__":
    main()
