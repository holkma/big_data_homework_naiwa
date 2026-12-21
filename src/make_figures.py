"""Figures for section 5.2 and EDA (owner: 马同学 / C).

Generates the four mandatory before/after cleaning comparison figures plus
two EDA figures under figures/fig_5_2_*.png, with conclusion-style captions
written to figures/fig_5_2_captions.json. Numbers in captions are computed
from the real input tables only; never run this on synthetic data for the
report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import PROCESSED, RAW, TIME_ZONE
from src.aggregate_daily import NEGATIVE_WORDS, POSITIVE_WORDS
from src.clean_posts import _load_trade_dates, normalize_text
from src.timeutil import assign_trade_date_vec


def _setup_style() -> None:
    plt.rcParams["font.sans-serif"] = ["SimSun", "Songti SC", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 300


def _map_raw(raw: pd.DataFrame, dates: pd.DatetimeIndex, start_date: str | None,
             end_date: str | None) -> pd.DataFrame:
    frame = raw.copy()
    frame["ts"] = pd.to_datetime(frame["ts"], errors="coerce")
    if getattr(frame["ts"].dt, "tz", None) is None:
        frame["ts"] = frame["ts"].dt.tz_localize(TIME_ZONE)
    else:
        frame["ts"] = frame["ts"].dt.tz_convert(TIME_ZONE)
    target = dates
    if start_date:
        target = target[target >= pd.Timestamp(start_date).normalize()]
    if end_date:
        target = target[target <= pd.Timestamp(end_date).normalize()]
    frame["trade_date"] = assign_trade_date_vec(frame["ts"], dates)
    frame = frame[frame["trade_date"].isin(target)].copy()
    frame["symbol"] = frame["symbol"].astype(str).str.strip().str.zfill(6)
    return frame


def _pseudo_shares(titles: pd.Series) -> dict[str, float]:
    pos = titles.astype(str).map(lambda t: sum(t.count(w) for w in POSITIVE_WORDS))
    neg = titles.astype(str).map(lambda t: sum(t.count(w) for w in NEGATIVE_WORDS))
    sentiment = np.select([pos > neg, neg > pos], [2, 0], default=1)
    total = len(sentiment)
    if total == 0:
        return {"正": np.nan, "中": np.nan, "负": np.nan}
    return {
        "正": float((sentiment == 2).mean()),
        "中": float((sentiment == 1).mean()),
        "负": float((sentiment == 0).mean()),
    }


def make_all_figures(
    raw: pd.DataFrame,
    posts: pd.DataFrame,
    trade_dates,
    out_dir: Path | str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    clean_log: pd.DataFrame | None = None,
) -> dict[str, str]:
    _setup_style()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dates = _load_trade_dates(trade_dates)
    target = dates
    if start_date:
        target = target[target >= pd.Timestamp(start_date).normalize()]
    if end_date:
        target = target[target <= pd.Timestamp(end_date).normalize()]
    before = _map_raw(raw, dates, start_date, end_date)
    after = posts.copy()
    after["trade_date"] = pd.to_datetime(after["trade_date"]).dt.normalize()
    after["symbol"] = after["symbol"].astype(str).str.strip().str.zfill(6)
    symbols = sorted(set(before["symbol"]).union(set(after["symbol"])))

    captions: dict[str, str] = {}

    # 1. Volume over time (before vs after).
    b_counts = before.groupby("trade_date").size().reindex(target, fill_value=0)
    a_counts = after.groupby("trade_date").size().reindex(target, fill_value=0)
    removed_ratio = 1 - len(after) / len(before) if len(before) else np.nan
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(target, b_counts.values, marker="o", ms=3, label=f"清洗前（n={len(before):,}）", color="#7f7f7f")
    ax.plot(target, a_counts.values, marker="s", ms=3, label=f"清洗后（n={len(after):,}）", color="#1f77b4")
    ax.set_title(f"清洗剔除 {removed_ratio:.1%} 的窗口内帖子，日均由 {b_counts.mean():.1f} 降至 {a_counts.mean():.1f} 条")
    ax.set_xlabel("交易日")
    ax.set_ylabel("帖子数（条）")
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    name = "fig_5_2_01_posts_by_date.png"
    fig.savefig(out / name)
    plt.close(fig)
    captions[name] = (
        f"图 5-2-1 清洗前后帖子数量对比。样本：窗口内原始 {len(before):,} 条、清洗后 {len(after):,} 条；"
        f"剔除比例 {removed_ratio:.1%}；排除项：窗口外与置顶帖、重复帖、广告帖、灌水帖。"
    )

    # 2. Length distribution (before vs after).
    raw_len = before["title_raw"].astype(str).map(lambda t: len(normalize_text(t).replace(" ", "")))
    clean_len = after["n_chars"].astype(int)
    short_removed = None
    if clean_log is not None:
        hit = clean_log.loc[clean_log["step"].astype(str).str.contains("灌水"), "removed"]
        short_removed = int(hit.iloc[0]) if len(hit) else None
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.arange(0, 61, 2)
    ax.hist(np.clip(raw_len, 0, 59), bins=bins, alpha=0.6, label=f"清洗前（n={len(raw_len):,}）", color="#7f7f7f")
    ax.hist(np.clip(clean_len, 0, 59), bins=bins, alpha=0.6, label=f"清洗后（n={len(clean_len):,}）", color="#d62728")
    ax.set_xlim(0, 60)
    ax.set_xlabel("标题长度（字符，0–59 截断显示）")
    ax.set_ylabel("帖子数（条）")
    short_text = f"其中灌水规则剔除 {short_removed:,} 条" if short_removed is not None else "短帖与低信息帖被剔除"
    ax.set_title(f"清洗后短标题基本消失（{short_text}）")
    ax.legend(frameon=False)
    fig.tight_layout()
    name = "fig_5_2_02_length_dist.png"
    fig.savefig(out / name)
    plt.close(fig)
    captions[name] = (
        f"图 5-2-2 清洗前后标题长度分布对比。样本：清洗前 {len(raw_len):,} 条、清洗后 {len(clean_len):,} 条；"
        f"清洗前 1–3 字短帖 {int((raw_len < 4).sum()):,} 条；{short_text}；长于 60 字的标题截断显示。"
    )

    # 3. Pseudo sentiment class shares (before vs after).
    b_share = _pseudo_shares(before["title_raw"])
    a_share = _pseudo_shares(after["title_raw"])  # cleaned raw titles for fair comparability
    labels = ["清洗前", "清洗后"]
    neu = [b_share["中"], a_share["中"]]
    pos = [b_share["正"], a_share["正"]]
    neg = [b_share["负"], a_share["负"]]
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(2)
    ax.bar(x, neg, label="负", color="#2ca02c")
    ax.bar(x, neu, bottom=neg, label="中", color="#bdbdbd")
    ax.bar(x, pos, bottom=np.array(neg) + np.array(neu), label="正", color="#d62728")
    for i in range(2):
        ax.text(i, neg[i] / 2, f"{neg[i]:.1%}", ha="center", va="center", fontsize=9)
        ax.text(i, neg[i] + neu[i] / 2, f"{neu[i]:.1%}", ha="center", va="center", fontsize=9)
        ax.text(i, neg[i] + neu[i] + pos[i] / 2, f"{pos[i]:.1%}", ha="center", va="center", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("占比")
    delta = (a_share["中"] - b_share["中"]) if np.isfinite(a_share["中"]) and np.isfinite(b_share["中"]) else np.nan
    ax.set_title(f"中性帖占比由 {b_share['中']:.1%} 变为 {a_share['中']:.1%}（变化 {delta:+.1%}）")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    name = "fig_5_2_03_sentiment_share.png"
    fig.savefig(out / name)
    plt.close(fig)
    captions[name] = (
        f"图 5-2-3 清洗前后正/中/负占比对比（关键词伪标签，非正式情绪分）。样本：清洗前 {len(before):,} 条、"
        f"清洗后 {len(after):,} 条；中性占比 {b_share['中']:.1%} → {a_share['中']:.1%}。"
    )

    # 4. Coverage heatmaps (before vs after).
    def matrix(frame: pd.DataFrame) -> np.ndarray:
        present = pd.crosstab(frame["symbol"], frame["trade_date"]).reindex(
            index=symbols, columns=target, fill_value=0
        )
        return (present.to_numpy() > 0).astype(float)

    m_before, m_after = matrix(before), matrix(after)
    cov_before = float(m_before.mean()) if m_before.size else np.nan
    cov_after = float(m_after.mean()) if m_after.size else np.nan
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, mat, title in ((axes[0], m_before, f"清洗前 覆盖率 {cov_before:.1%}"),
                           (axes[1], m_after, f"清洗后 覆盖率 {cov_after:.1%}")):
        ax.imshow(mat, aspect="auto", cmap="Greys", interpolation="nearest", vmin=0, vmax=1)
        ax.set_title(title)
        ax.set_xlabel("交易日")
        ax.set_xticks([0, max(len(target) - 1, 0)], [str(target[0].date()), str(target[-1].date())] if len(target) else [])
    axes[0].set_ylabel("股票")
    if len(symbols) <= 12:
        axes[0].set_yticks(range(len(symbols)), symbols)
    fig.suptitle(f"股票×交易日覆盖率由 {cov_before:.1%} 提升到 {cov_after:.1%}（深色=有帖）")
    fig.tight_layout()
    name = "fig_5_2_04_missing_heatmap.png"
    fig.savefig(out / name)
    plt.close(fig)
    captions[name] = (
        f"图 5-2-4 清洗前后股票×交易日覆盖率热力图。样本：{len(symbols)} 只股票 × {len(target)} 个交易日"
        f"（{len(symbols) * len(target):,} 个股票日）；覆盖率 {cov_before:.1%} → {cov_after:.1%}；"
        "排除项：广告帖与灌水帖被剔除，零帖股票日记为缺失。"
    )

    # EDA 1: cleaned daily post volume.
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(target, a_counts.values, color="#1f77b4", width=0.8)
    ax.set_title(f"清洗后日均帖子 {a_counts.mean():.1f} 条，单日最高 {a_counts.max():.0f} 条")
    ax.set_xlabel("交易日")
    ax.set_ylabel("清洗后帖子数（条）")
    fig.autofmt_xdate()
    fig.tight_layout()
    name = "fig_5_2_eda_01_daily_posts.png"
    fig.savefig(out / name)
    plt.close(fig)
    captions[name] = (
        f"图 5-2-EDA-1 清洗后帖子量的时间分布。样本：{len(after):,} 条帖子、{int((a_counts > 0).sum())}/{len(target)} 个交易日有帖。"
    )

    # EDA 2: symbol x date post-count heatmap.
    counts = pd.crosstab(after["symbol"], after["trade_date"]).reindex(
        index=symbols, columns=target, fill_value=0
    )
    fig, ax = plt.subplots(figsize=(12, 4.5))
    image = ax.imshow(counts.to_numpy(), aspect="auto", cmap="Blues", interpolation="nearest")
    ax.set_title(f"股票×交易日发帖量分布（总样本 {len(after):,} 条；空白格为零帖日）")
    ax.set_xlabel("交易日")
    ax.set_xticks([0, max(len(target) - 1, 0)], [str(target[0].date()), str(target[-1].date())] if len(target) else [])
    ax.set_ylabel("股票")
    if len(symbols) <= 12:
        ax.set_yticks(range(len(symbols)), symbols)
    fig.colorbar(image, ax=ax, label="帖子数（条）")
    fig.tight_layout()
    name = "fig_5_2_eda_02_symbol_heatmap.png"
    fig.savefig(out / name)
    plt.close(fig)
    captions[name] = (
        f"图 5-2-EDA-2 股票×交易日发帖量热力图。样本：{len(symbols)} 只股票 × {len(target)} 个交易日；"
        "空白格表示该股票当日清洗后无帖。"
    )

    captions_path = out / "fig_5_2_captions.json"
    captions_path.write_text(json.dumps(captions, ensure_ascii=False, indent=2), encoding="utf-8")
    return captions


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw 5.2 comparison and EDA figures.")
    parser.add_argument("--raw", type=Path, default=RAW / "posts_raw.parquet")
    parser.add_argument("--posts", type=Path, default=PROCESSED / "posts.parquet")
    parser.add_argument("--calendar", type=Path, required=True)
    parser.add_argument("--log", type=Path, default=PROCESSED / "clean_log.csv")
    parser.add_argument("--out", type=Path, default=PROCESSED.parent.parent / "figures")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    args = parser.parse_args(argv)
    raw = pd.read_parquet(args.raw)
    posts = pd.read_parquet(args.posts)
    log = pd.read_csv(args.log) if args.log.is_file() else None
    captions = make_all_figures(raw, posts, args.calendar, args.out,
                                start_date=args.start, end_date=args.end, clean_log=log)
    for name, caption in captions.items():
        print(f"{name}: {caption}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
