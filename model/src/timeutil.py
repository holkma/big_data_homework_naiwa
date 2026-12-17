# -*- coding: utf-8 -*-
"""交易日对齐。全组唯一实现，其他人只能 import，不许各写一份。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import TZ


def load_trade_dates(force: bool = False) -> pd.DatetimeIndex:
    """取 A 股交易日历（akshare，免费无 token），本地缓存为 parquet。"""
    from config import DATA_RAW

    cache = DATA_RAW / "trade_dates.parquet"
    if cache.exists() and not force:
        s = pd.read_parquet(cache)["trade_date"]
        return pd.DatetimeIndex(pd.to_datetime(s))

    import akshare as ak

    df = ak.tool_trade_date_hist_sina()
    col = "trade_date" if "trade_date" in df.columns else df.columns[0]
    d = pd.to_datetime(df[col]).drop_duplicates().sort_values()
    pd.DataFrame({"trade_date": d}).to_parquet(cache, index=False)
    return pd.DatetimeIndex(d)


def assign_trade_date(ts, trade_dates: pd.DatetimeIndex):
    """单条时间 → 归属交易日。

    规则：t 日 15:00 之前归 t 日；15:00 之后归下一个交易日；非交易日顺延。
    这是防未来函数的第一道闸门：只有 t 日收盘前发布的帖子，才能用来预测 t+1。
    """
    if pd.isna(ts):
        return pd.NaT
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(TZ).tz_localize(None)

    day = ts.normalize()
    if ts.hour >= 15:
        day = day + pd.Timedelta(days=1)

    arr = np.asarray(trade_dates.values, dtype="datetime64[ns]")
    idx = int(np.searchsorted(arr, np.datetime64(day), side="left"))
    if idx >= len(arr):
        return pd.NaT
    return pd.Timestamp(arr[idx])


def assign_trade_date_vec(ts: pd.Series, trade_dates: pd.DatetimeIndex) -> pd.Series:
    """向量化版本，10 万条帖子应在 1 秒内完成。"""
    t = pd.to_datetime(ts)
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_convert(TZ).dt.tz_localize(None)

    base = t.dt.normalize()
    target = base.where(t.dt.hour < 15, base + pd.Timedelta(days=1))

    arr = np.asarray(trade_dates.values, dtype="datetime64[ns]")
    tv = target.values.astype("datetime64[ns]")
    idx = np.searchsorted(arr, tv, side="left")

    na = np.datetime64("NaT", "ns")
    ok = idx < len(arr)
    out = np.full(len(t), na, dtype="datetime64[ns]")
    out[ok] = arr[idx[ok]]
    return pd.Series(pd.to_datetime(out), index=ts.index)


if __name__ == "__main__":
    # 自检：不联网也能跑（用手造的交易日历）
    cal = pd.DatetimeIndex(pd.to_datetime(["2026-12-10", "2026-12-11", "2026-12-14"]))
    cases = [
        ("2026-12-11 14:59:00", "2026-12-11"),
        ("2026-12-11 15:00:00", "2026-12-14"),
        ("2026-12-12 10:00:00", "2026-12-14"),   # 周六
    ]
    for raw, want in cases:
        got = assign_trade_date(raw, cal)
        flag = "OK " if str(got.date()) == want else "FAIL"
        print(f"{flag} {raw} -> {got.date()} (期望 {want})")

    s = pd.Series(pd.to_datetime([c[0] for c in cases]))
    print(assign_trade_date_vec(s, cal).dt.date.tolist())
