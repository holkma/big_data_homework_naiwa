# -*- coding: utf-8 -*-
"""多空回测：用测试集预测做排序组合，扣掉交易成本。

用法（在 model/ 目录下）：
    python -m src.backtest                    # 默认用 macro_f1 最好的模型
    python -m src.backtest --model M3_all_lr
    python -m src.backtest --long-only        # 只做多

产物：
    data/processed/backtest_<model>.csv      每日净值
    figures/fig_5_4_backtest_<model>.png     累计收益曲线

口径（写进报告 5.4）：
    每日按 p_up 排序，做多前 20%、做空后 20%，等权；
    次日收益用 ret_1_fwd（t→t+1 收盘价），因此是「收盘建仓、次日收盘平仓」，
    不偷价；双边成本 0.2%，按换手扣。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import COST_BOTH_SIDES, DATA_PROC, FIGURES

PRED = DATA_PROC / "test_pred.parquet"
METRICS = DATA_PROC / "metrics.csv"
QUANTILE = 0.2


def load_pred(model: str | None, path: Path = PRED) -> tuple[pd.DataFrame, str]:
    if not path.exists() and path.suffix == ".parquet":
        path = path.with_suffix(".csv")
    if not path.exists():
        raise SystemExit(f"缺少预测文件 {path}，先跑 python -m src.train")
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, dtype={"symbol": str})

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    if model is None:
        metrics = path.with_name(METRICS.name)
        if metrics.exists():
            m = pd.read_csv(metrics).sort_values("macro_f1", ascending=False)
            model = str(m.iloc[0]["model"])
        else:
            model = sorted(df["model"].unique())[-1]
    sub = df[df["model"] == model].copy()
    if sub.empty:
        raise SystemExit(f"预测里没有模型 {model}，可选：{sorted(df['model'].unique())}")
    return sub, model


def run(df: pd.DataFrame, long_only: bool = False) -> pd.DataFrame:
    rows = []
    for date, g in df.groupby("trade_date", observed=True):
        g = g.dropna(subset=["p_up", "ret_1_fwd"])
        if len(g) < 10:
            continue
        g = g.sort_values("p_up")
        k = max(1, int(len(g) * QUANTILE))
        short = g.head(k)
        long = g.tail(k)

        r_long = long["ret_1_fwd"].mean()
        r_short = short["ret_1_fwd"].mean()
        ret = r_long if long_only else (r_long - r_short)

        # 换手成本：每天全部换仓，按 2×k/组合规模 近似双边成本
        cost = COST_BOTH_SIDES * (1 if long_only else 2)
        rows.append({
            "trade_date": date,
            "n_long": len(long), "n_short": 0 if long_only else len(short),
            "r_long": r_long, "r_short": None if long_only else r_short,
            "gross": ret, "cost": cost, "net": ret - cost,
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values("trade_date").reset_index(drop=True)
    out["nav"] = (1 + out["net"]).cumprod()
    out["nav_bh"] = (1 + df.groupby("trade_date", observed=True)["ret_1_fwd"].mean()
                     .reindex(out["trade_date"]).values).cumprod()
    return out


def stats(bt: pd.DataFrame) -> dict:
    if bt.empty:
        return {}
    n = len(bt)
    total = bt["nav"].iloc[-1] - 1
    ann = (1 + total) ** (252 / max(n, 1)) - 1
    vol = bt["net"].std() * np.sqrt(252)
    sharpe = (bt["net"].mean() * 252 - 0.02) / vol if vol > 0 else np.nan
    dd = (bt["nav"] / bt["nav"].cummax() - 1).min()

    monthly = bt.set_index("trade_date")["net"]
    for freq in ("ME", "M"):                     # pandas 2.2+ 用 ME，旧版用 M
        try:
            m_win = (monthly.resample(freq).sum() > 0).mean()
            break
        except ValueError:
            continue
    else:
        m_win = np.nan

    return {
        "交易日数": n,
        "累计收益": f"{total:.2%}",
        "年化收益": f"{ann:.2%}",
        "年化波动": f"{vol:.2%}",
        "夏普": f"{sharpe:.2f}",
        "最大回撤": f"{dd:.2%}",
        "日胜率": f"{(bt['net'] > 0).mean():.1%}",
        "月胜率": f"{m_win:.1%}" if m_win == m_win else "—",
        "平均单日净收益": f"{bt['net'].mean():.3%}",
    }


def plot(bt: pd.DataFrame, model: str, path):
    from src.plotstyle import setup

    setup()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.4), dpi=200)
    ax.plot(bt["trade_date"], bt["nav"], label="多空策略（扣成本）", linewidth=1.4)
    ax.plot(bt["trade_date"], bt["nav_bh"], label="全样本等权基准", linewidth=1.0, linestyle="--")
    ax.axhline(1, color="gray", linewidth=0.6)
    ax.set_ylabel("净值")
    ax.set_title(f"多空回测 · {model}", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"图已保存：{path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--long-only", action="store_true")
    ap.add_argument("--predictions", type=Path, default=PRED, help="要回测的测试集预测文件")
    ap.add_argument("--output-dir", type=Path, help="另存本次净值表和图表")
    args = ap.parse_args()

    df, model = load_pred(args.model, args.predictions)
    print(f"模型 {model}，{len(df):,} 条预测，{df['trade_date'].nunique()} 个交易日")

    bt = run(df, long_only=args.long_only)
    if bt.empty:
        raise SystemExit("回测为空：交易日不足或每期股票数 < 10")

    print("\n=== 回测结果 ===")
    for k, v in stats(bt).items():
        print(f"  {k:<12} {v}")

    suffix = f"{model}{'_longonly' if args.long_only else ''}"
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    out = (args.output_dir or DATA_PROC) / f"backtest_{suffix}.csv"
    bt.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n净值已保存：{out}")
    try:
        plot(bt, suffix, (args.output_dir or FIGURES) / f"fig_5_4_backtest_{suffix}.png")
    except ImportError:
        print("[warn] 没装 matplotlib，跳过绘图：pip install matplotlib")

    print(f"\n测试集 {df['trade_date'].nunique()} 个交易日，实际满足回测条件的有 {len(bt)} 日。")


if __name__ == "__main__":
    main()
