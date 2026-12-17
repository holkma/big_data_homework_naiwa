# -*- coding: utf-8 -*-
"""行情与情绪代理面板（akshare，免费无 token）。

用途：
    - bars.parquet          日线（前复权）→ 标签与量价特征
    - comment_panel.parquet 千股千评的机构参与度（日频）→ 情绪代理特征

用法（在 model/ 目录下）：
    python -m src.market 600519          # 单只试跑
    python -m src.market --all           # 全股票池（60 只，约 10 分钟）

注意：需要 `pip install akshare`。接口名在不同版本间有差异，
本模块对每个接口都做了 try/except 并打印实际列名，出问题照着报错改。
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from config import DATA_PROC, EVENT_END, EVENT_START, STOCK_POOL

BARS_OUT = DATA_PROC / "bars.parquet"
COMMENT_OUT = DATA_PROC / "comment_panel.parquet"

# akshare 中文列 → 我们的英文列（东财源）
BAR_MAP = {
    "日期": "trade_date",
    "开盘": "open",
    "收盘": "close",
    "最高": "high",
    "最低": "low",
    "成交量": "volume",
    "成交额": "amount",
    "振幅": "amp_pct",
    "涨跌幅": "pct_chg",
    "换手率": "turnover",
}
# 腾讯源：列名是英文，且没有涨跌幅/振幅/换手率
TX_MAP = {
    "date": "trade_date", "open": "open", "close": "close",
    "high": "high", "low": "low", "volume": "volume", "amount": "amount",
}
COMMENT_MAP = {"交易日": "trade_date", "机构参与度": "inst_part"}

TARGET_COLS = ["symbol", "trade_date", "open", "high", "low", "close",
               "volume", "amount", "turnover", "amp_pct", "pct_chg", "bar_src"]

# 行情源优先级：东财最全，被限流就切腾讯
_STATE = {"src": "em", "warned": False}


def _norm(df: pd.DataFrame, mapping: dict, symbol: str, src: str) -> pd.DataFrame:
    df = df.rename(columns=mapping)
    df["symbol"] = symbol
    df["bar_src"] = src
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    for c in TARGET_COLS:
        if c not in df.columns:
            df[c] = pd.NA
    return df[TARGET_COLS]


def _bars_em(ak, symbol: str) -> pd.DataFrame:
    df = ak.stock_zh_a_hist_em(
        symbol=symbol, period="daily",
        start_date=EVENT_START.replace("-", ""),
        end_date=EVENT_END.replace("-", ""),
        adjust="qfq",
    )
    return _norm(df, BAR_MAP, symbol, "em") if df is not None and not df.empty else pd.DataFrame()


def _bars_tx(ak, symbol: str) -> pd.DataFrame:
    from config import sina_prefix

    df = ak.stock_zh_a_hist_tx(
        symbol=f"{sina_prefix(symbol)}{symbol}",
        start_date=EVENT_START.replace("-", ""),
        end_date=EVENT_END.replace("-", ""),
        adjust="qfq",
    )
    return _norm(df, TX_MAP, symbol, "tx") if df is not None and not df.empty else pd.DataFrame()


def _bars_sina(ak, symbol: str) -> pd.DataFrame:
    from config import sina_prefix

    df = ak.stock_zh_a_hist_sina(symbol=f"{sina_prefix(symbol)}{symbol}")
    if df is None or df.empty:
        return pd.DataFrame()
    return _norm(df, TX_MAP, symbol, "sina")


def fetch_bars(symbol: str) -> pd.DataFrame:
    """按优先级取日线；东财被限流就自动切腾讯，避免整轮空跑。"""
    ak = _ak()
    order = ["em", "tx", "sina"] if _STATE["src"] == "em" else ["tx", "sina", "em"]
    fn = {"em": _bars_em, "tx": _bars_tx, "sina": _bars_sina}

    for name in order:
        try:
            df = fn[name](ak, symbol)
            if df is not None and not df.empty:
                if name != _STATE["src"] and not _STATE["warned"]:
                    print(f"    [note] 已切换到 {name} 源")
                    _STATE["warned"] = True
                _STATE["src"] = name
                return df
        except Exception as e:                   # noqa: BLE001
            msg = str(e)
            if name == "em" and ("限流" in msg or "RateLimit" in type(e).__name__):
                if _STATE["src"] == "em":
                    print("    [note] 东财行情接口被限流，后续改用腾讯源")
                _STATE["src"] = "tx"
            else:
                print(f"    [{name}] {type(e).__name__}: {msg[:80]}")
    return pd.DataFrame()


def _ak():
    try:
        import akshare as ak
        return ak
    except ImportError as e:
        import sys
        raise SystemExit(
            f"没装 akshare（当前解释器：{sys.executable}）\n"
            f"  {e}\n"
            "  如果 pip 装在别的环境，请用同一个 python 装：\n"
            f"  {sys.executable} -m pip install akshare"
        )


def check_env():
    """自检：确认当前解释器能 import akshare，且接口能真的取到数。"""
    import sys
    import traceback

    print(f"解释器：{sys.executable}")
    try:
        import akshare as ak
        print(f"akshare：{ak.__version__}")
    except Exception:                            # noqa: BLE001
        print("akshare 导入失败：")
        traceback.print_exc()
        return False

    print("\n测试 1：stock_zh_a_hist（日线）")
    try:
        df = ak.stock_zh_a_hist(
            symbol="600519", period="daily",
            start_date="20261101", end_date="20261212", adjust="qfq",
        )
        print(f"  OK，{len(df)} 行，列：{list(df.columns)}")
        print(df.head(2).to_string(index=False))
    except Exception:                            # noqa: BLE001
        print("  失败：")
        traceback.print_exc()

    print("\n测试 2：stock_comment_detail_zlkp_jgcyd_em（机构参与度）")
    try:
        df2 = ak.stock_comment_detail_zlkp_jgcyd_em(symbol="600519")
        print(f"  OK，{len(df2)} 行，列：{list(df2.columns)}")
    except Exception:                            # noqa: BLE001
        print("  失败（这个失败不影响主流程）：")
        traceback.print_exc()

    return True


def save_df(df: pd.DataFrame, path):
    try:
        df.to_parquet(path, index=False)
        print(f"已保存：{path}")
    except Exception as e:                       # noqa: BLE001
        alt = path.with_suffix(".csv")
        df.to_csv(alt, index=False, encoding="utf-8-sig")
        print(f"[warn] parquet 失败（{type(e).__name__}），改存 {alt}")


def fetch_comment(symbol: str) -> pd.DataFrame:
    """千股千评 · 机构参与度（日频历史）。取不到就返回空表，不阻塞主流程。"""
    ak = _ak()
    try:
        df = ak.stock_comment_detail_zlkp_jgcyd_em(symbol=symbol)
    except Exception as e:                       # noqa: BLE001
        print(f"    [warn] 机构参与度取不到：{type(e).__name__}: {e}")
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()

    missing = [c for c in COMMENT_MAP if c not in df.columns]
    if missing:
        print(f"    [warn] 缺少列 {missing}，实际列：{list(df.columns)}")

    df = df.rename(columns=COMMENT_MAP)
    keep = [c for c in ["trade_date", "inst_part"] if c in df.columns]
    df = df[keep].copy()
    df["symbol"] = symbol
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df


def append(path, new: pd.DataFrame, keys):
    if new.empty:
        return
    if path.exists():
        old = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        allp = pd.concat([old, new], ignore_index=True)
    else:
        allp = new
    allp = allp.drop_duplicates(subset=keys, keep="last").sort_values(keys)
    save_df(allp, path)
    print(f"    累计 {len(allp):,} 行，覆盖 {allp['symbol'].nunique()} 只股票")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol", nargs="?")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--check", action="store_true", help="只做环境与接口自检，不抓数据")
    args = ap.parse_args()

    if args.check:
        ok = check_env()
        print("\n自检结论：", "可以继续" if ok else "先解决 akshare 导入问题")
        return

    symbols = list(STOCK_POOL) if args.all else [args.symbol]
    if not symbols or symbols == [None]:
        ap.error("要么给一个股票代码，要么加 --all")

    ak = _ak()
    print(f"akshare {getattr(ak, '__version__', '?')}，区间 {EVENT_START} ~ {EVENT_END}，"
          f"{len(symbols)} 只\n")

    ok_bars = 0
    for i, sym in enumerate(symbols, 1):
        print(f"[{i}/{len(symbols)}] {sym} {STOCK_POOL.get(sym, '')}")
        try:
            bars = fetch_bars(sym)
            if not bars.empty:
                append(BARS_OUT, bars, ["symbol", "trade_date"])
                ok_bars += 1
            else:
                print("    [warn] 行情为空")
        except Exception as e:                   # noqa: BLE001
            import traceback
            print(f"    [error] 行情失败：{type(e).__name__}: {e}")
            if i == 1:
                traceback.print_exc()            # 第一只失败时打印完整堆栈
        try:
            cm = fetch_comment(sym)
            if not cm.empty:
                append(COMMENT_OUT, cm, ["symbol", "trade_date"])
        except Exception as e:                   # noqa: BLE001
            print(f"    [warn] 千股千评失败：{type(e).__name__}: {e}")
        time.sleep(0.8)

    print(f"\n行情成功 {ok_bars}/{len(symbols)} 只")
    if ok_bars == 0:
        print("全部失败 —— 先跑 python -m src.market --check 看具体报错")

    for p in (BARS_OUT, COMMENT_OUT):
        if p.exists():
            d = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
            print(f"\n{p.name}: {len(d):,} 行，{d['symbol'].nunique()} 只股票，"
                  f"{pd.to_datetime(d['trade_date']).min().date()} ~ "
                  f"{pd.to_datetime(d['trade_date']).max().date()}")


if __name__ == "__main__":
    main()
