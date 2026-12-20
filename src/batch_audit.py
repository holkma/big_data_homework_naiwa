"""Batch audit helpers for the dual-window exports (announcements / news / bars / comment panel).

被 notebook 单元 1（双窗口数据读取与核对）和单元 2、3 引用：

    from src.batch_audit import TABLES, profile_export, read_export

    export = read_export(data_dir, table)      # -> (Path, DataFrame) | None
    summary = profile_export(frame, table)     # -> dict: rows / symbols / first_date / last_date
                                               #          duplicate_keys / missing

数据目录约定（与 `model/data` 一致，均被 .gitignore 忽略，不入库）：

    data_dir/raw/        announcements_raw.{parquet,csv}, news_raw.{parquet,csv}
    data_dir/processed/  bars.*, comment_panel.*

Owner: 卢嘉伟（D） · 2026-12-20 · 补上 notebook 引用但仓库里缺的模块。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# 四张导出表（顺序与 notebook 里的循环一致）
TABLES = ("announcements_raw", "news_raw", "bars", "comment_panel")

# 每张表放在 data_dir 的哪个子目录
SUB_DIR = {
    "announcements_raw": "raw",
    "news_raw": "raw",
    "bars": "processed",
    "comment_panel": "processed",
}

# 时间列 / 业务主键（用于 min/max 日期与重复行统计）
DATE_COL = {
    "announcements_raw": "ts",
    "news_raw": "ts",
    "bars": "trade_date",
    "comment_panel": "trade_date",
}
BUSINESS_KEY = {
    "announcements_raw": ["symbol", "title_raw", "ts"],
    "news_raw": ["symbol", "title_raw", "ts"],
    "bars": ["symbol", "trade_date"],
    "comment_panel": ["symbol", "trade_date"],
}


def _find(data_dir, table: str) -> Path | None:
    """在 data_dir 下找某张表（parquet 优先，其次 csv）。找不到返回 None。"""
    data_dir = Path(data_dir)
    stem = data_dir / SUB_DIR.get(table, "") / table
    for suffix in (".parquet", ".csv"):
        p = stem.with_suffix(suffix)
        if p.is_file():
            return p
    return None


def read_export(data_dir, table: str):
    """读一张导出表。返回 (Path, DataFrame)；文件不存在返回 None。"""
    p = _find(data_dir, table)
    if p is None:
        return None
    if p.suffix == ".parquet":
        frame = pd.read_parquet(p)
    else:
        frame = pd.read_csv(p, dtype={"symbol": str})
    return p, frame


def profile_export(frame: pd.DataFrame, table: str) -> dict:
    """体检一张表：行数 / 股票数 / 日期范围 / 业务键重复数 / 逐列缺失率。"""
    df = frame
    out: dict = {"rows": int(len(df))}

    if "symbol" in df.columns:
        out["symbols"] = int(df["symbol"].astype(str).str.strip().str.zfill(6).nunique())
    else:
        out["symbols"] = None

    dcol = DATE_COL.get(table)
    if dcol and dcol in df.columns:
        dates = pd.to_datetime(df[dcol], errors="coerce").dropna()
        out["first_date"] = str(dates.min())[:10] if len(dates) else None
        out["last_date"] = str(dates.max())[:10] if len(dates) else None
    else:
        out["first_date"] = out["last_date"] = None

    keys = [k for k in BUSINESS_KEY.get(table, []) if k in df.columns]
    out["duplicate_keys"] = int(df.duplicated(subset=keys).sum()) if keys else 0

    missing = {}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            # 数值列的 -1 是「取不到」的占位（read_cnt/comment_cnt），一并算作缺失
            m = s.isna() | (s == -1)
        else:
            m = s.isna()
        # 注意：值是 dict 而不是标量。notebook 里用 pd.DataFrame(summary["missing"]).T，
        # pandas 3.1 不接受「全标量」的 dict。
        missing[col] = {"missing_rate": round(float(m.mean()), 4)}
    out["missing"] = missing
    return out
