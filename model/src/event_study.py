# -*- coding: utf-8 -*-
"""公告事件研究（8 个月长窗口那条线）。

问题：利好公告之后，次日有没有超额收益？利空之后是不是真的跌？
方法：把公告日对齐到交易日，算事件日之后的「超额收益」（个股收益 − 当日全样本均值），
      再按事件类型分组比较均值、中位数与 t 值。

用法（在 model/ 目录下）：
    python -m src.event_study                 # 全部分析
    python -m src.event_study --horizon 3     # 只看 t+1..t+3 累计
    python -m src.event_study --same-day      # 假设公告盘前发布（默认按盘后处理）

产物：
    data/processed/event_study.csv
    figures/fig_5_3_event_study.png

口径说明（写进报告 5.3）：
· 巨潮的 announcementTime 多为 00:00（只有日期），无法判断盘前/盘后。
  按 A 股惯例，公告多在收盘后发布，因此默认「事件日 = 公告日的下一个交易日」。
· 超额收益用「横截面均值」作市场基准（等权全样本），不需要额外指数数据。
· t 值用 Welch 式近似（均值 / (标准差/√n)），不依赖 scipy。
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from config import DATA_PROC, DATA_RAW, FIGURES


def _read(stem, base):
    for ext in (".parquet", ".csv"):
        p = base / f"{stem}{ext}"
        if p.exists():
            return pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
    return None


def load_data():
    ann = _read("announcements_events", DATA_RAW)
    if ann is None:
        ann = _read("announcements_raw", DATA_RAW)
    bars = _read("bars", DATA_PROC)
    if ann is None:
        raise SystemExit("缺公告数据，先跑 python -m src.announce --all --tag")
    if bars is None:
        raise SystemExit("缺行情数据，先跑 python -m src.market --all")
    return ann, bars


# ---------------------------------------------------------------- 对齐
def forward_returns(bars: pd.DataFrame, horizons=(1, 3, 5)) -> pd.DataFrame:
    """每只股票的未来 h 日收益（只用收盘价，t 日收盘后可得）。"""
    b = bars.copy()
    b["trade_date"] = pd.to_datetime(b["trade_date"])
    b = b.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    by = b.groupby("symbol", observed=True)
    for h in horizons:
        b[f"ret_{h}f"] = by["close"].transform(lambda s, h=h: s.shift(-h) / s - 1)
    return b


def excess_returns(b: pd.DataFrame, horizons=(1, 3, 5)) -> pd.DataFrame:
    """减去当日横截面均值，得到超额收益。"""
    out = b.copy()
    for h in horizons:
        col = f"ret_{h}f"
        out[f"ex_{h}"] = out[col] - out.groupby("trade_date", observed=True)[col].transform("mean")
    return out


def attach_event_date(ann: pd.DataFrame, trade_dates: pd.Series,
                      same_day: bool = False) -> pd.DataFrame:
    """公告时间 → 事件交易日。"""
    a = ann.copy()
    a["ts"] = pd.to_datetime(a["ts"], utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    cal = np.array(sorted(pd.to_datetime(trade_dates).unique()))

    def to_trade_date(row):
        d = row["ts"].normalize()
        has_time = (row["ts"].hour, row["ts"].minute) != (0, 0)
        after_close = has_time and row["ts"].hour >= 15
        if same_day:
            target = d
        else:
            # 盘后或时间未知 → 下一个交易日；盘前（<09:30）→ 当日
            pre_open = has_time and row["ts"].hour < 9
            target = d if pre_open else d + pd.Timedelta(days=1)
            if after_close:
                target = d + pd.Timedelta(days=1)
        idx = np.searchsorted(cal, np.datetime64(target), side="left")
        return pd.Timestamp(cal[idx]) if idx < len(cal) else pd.NaT

    a["event_date"] = a.apply(to_trade_date, axis=1)
    return a.dropna(subset=["event_date"])


def build_event_sample(ann, bars, horizons=(1, 3, 5), same_day=False) -> pd.DataFrame:
    b = excess_returns(forward_returns(bars, horizons), horizons)
    b["symbol"] = b["symbol"].astype(str).str.zfill(6)
    ann = ann.copy()
    ann["symbol"] = ann["symbol"].astype(str).str.zfill(6)
    a = attach_event_date(ann, b["trade_date"], same_day=same_day)

    keep = ["symbol", "event_date", "title_raw", "event_dir"] + \
           [c for c in a.columns if c.startswith(("good_", "bad_"))] + \
           (["ann_type"] if "ann_type" in a.columns else [])
    a = a[keep]

    ev = a.merge(
        b[["symbol", "trade_date"] + [f"ex_{h}" for h in horizons]],
        left_on=["symbol", "event_date"], right_on=["symbol", "trade_date"], how="left",
    ).drop(columns=["trade_date"])
    return ev


# ---------------------------------------------------------------- 统计
def tstat(x: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce").dropna()
    if len(x) < 3 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))


def summarize(df: pd.DataFrame, by: str, col: str) -> pd.DataFrame:
    g = df.groupby(by, observed=True)[col]
    out = pd.DataFrame({
        "样本数": g.size(),
        "均值(%)": (g.mean() * 100).round(3),
        "中位数(%)": (g.median() * 100).round(3),
        "胜率(%)": (g.apply(lambda s: (s > 0).mean()) * 100).round(1),
        "t值": g.apply(tstat).round(2),
    })
    return out.sort_values("均值(%)", ascending=False)


def summarize_stock_days(ev: pd.DataFrame, col: str) -> pd.DataFrame:
    """每个方向内，同一股票和事件日只计一次，核对结论对计数单位的敏感性。"""
    from scipy.stats import t

    stock_days = ev.dropna(subset=[col]).drop_duplicates(["event_dir", "symbol", "event_date"]).copy()
    stock_days["方向"] = stock_days["event_dir"].map({1: "利好", 0: "中性", -1: "利空"})
    out = summarize(stock_days, "方向", col)
    grouped = stock_days.groupby("方向", observed=True)[col]
    out["双侧 p 值"] = (2 * t.sf(grouped.apply(tstat).abs().reindex(out.index), out["样本数"] - 1)).round(4)
    return out


def run(ann, bars, horizon=1, same_day=False):
    # 先核对公司名：searchkey 模糊匹配会混入别家公司的公告（实测约 18%）
    from src.announce import filter_matched

    ann = filter_matched(ann)
    ev = build_event_sample(ann, bars, same_day=same_day)
    col = f"ex_{horizon}"
    ev = ev.dropna(subset=[col])

    print(f"\n事件样本：{len(ev):,} 条公告，{ev['symbol'].nunique()} 只股票，"
          f"{ev['event_date'].min().date()} ~ {ev['event_date'].max().date()}")
    print(f"收益窗口：事件日后第 {horizon} 个交易日（超额 = 个股 − 当日横截面均值）")

    base = excess_returns(forward_returns(bars, (horizon,)), (horizon,))[f"ex_{horizon}"]
    print(f"\n基准（全部股票日）：均值 {base.mean()*100:.3f}%  n={len(base):,}")

    print("\n=== 按方向分组 ===")
    ev["方向"] = ev["event_dir"].map({1: "利好", 0: "中性", -1: "利空"})
    print(summarize(ev, "方向", col).to_string())
    by_stock_day = summarize_stock_days(ev, col)
    print("\n=== 同一方向按股票和事件日合并 ===")
    print(by_stock_day.to_string())
    by_stock_day.to_csv(DATA_PROC / f"event_study_stock_day_h{horizon}.csv", encoding="utf-8-sig")

    print("\n=== 按事件类型分组（只列样本数 ≥ 10 的）===")
    type_cols = [c for c in ev.columns if c.startswith(("good_", "bad_"))]
    rows = []
    for c in type_cols:
        sub = ev[ev[c] == 1]
        if len(sub) < 10:
            continue
        rows.append({
            "事件类型": c.replace("good_", "利好·").replace("bad_", "利空·"),
            "样本数": len(sub),
            "均值(%)": round(sub[col].mean() * 100, 3),
            "中位数(%)": round(sub[col].median() * 100, 3),
            "胜率(%)": round((sub[col] > 0).mean() * 100, 1),
            "t值": round(tstat(sub[col]), 2),
        })
    if rows:
        t = pd.DataFrame(rows).sort_values("均值(%)", ascending=False)
        print(t.to_string(index=False))
        t.to_csv(DATA_PROC / "event_study.csv", index=False, encoding="utf-8-sig")
        print(f"\n明细已保存：{DATA_PROC / 'event_study.csv'}")
        try:
            plot(t, horizon, FIGURES / "fig_5_3_event_study.png")
        except ImportError:
            print("[warn] 没装 matplotlib，跳过绘图")
    else:
        print("  样本不足（每类 < 10 条），检查公告是否已打标：--tag")

    return ev


def plot(t: pd.DataFrame, horizon: int, path):
    from src.plotstyle import setup

    setup()
    import matplotlib.pyplot as plt

    t = t.sort_values("均值(%)")
    colors = ["#c0504d" if "利空" in x else "#4f81bd" for x in t["事件类型"]]
    fig, ax = plt.subplots(figsize=(6.8, 0.5 * len(t) + 1.8), dpi=200)
    bars = ax.barh(t["事件类型"], t["均值(%)"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)

    span = max(abs(t["均值(%)"].max()), abs(t["均值(%)"].min()), 0.1)
    for bar, v, n in zip(bars, t["均值(%)"], t["样本数"]):
        offset = span * 0.03
        ax.text(
            v + (offset if v >= 0 else -offset), bar.get_y() + bar.get_height() / 2,
            f"{v:+.2f}%  n={n}",
            va="center", ha="left" if v >= 0 else "right", fontsize=7.5,
        )
    ax.set_xlim(-span * 1.6, span * 1.6)
    ax.set_xlabel(f"事件后第 {horizon} 日超额收益均值 (%)")
    ax.set_title("公告事件研究：利好 vs 利空", fontsize=10)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"图已保存：{path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=1, choices=[1, 3, 5])
    ap.add_argument("--same-day", action="store_true",
                    help="假设公告盘前发布，事件日=公告当日（默认按盘后，用下一个交易日）")
    args = ap.parse_args()

    ann, bars = load_data()
    if "event_dir" not in ann.columns:
        print("公告表没有 event_dir，就地打标（等价于 --tag）")
        from src.announce import tag_events

        ann = tag_events(ann)
    run(ann, bars, horizon=args.horizon, same_day=args.same_day)


if __name__ == "__main__":
    main()
