# -*- coding: utf-8 -*-
"""M0–M4 模型 + 时序交叉验证。这是「情绪到底有没有用」的正面回答。

用法（在 model/ 目录下）：
    python -m src.train                  # 跑全部模型，出指标表
    python -m src.train --fast           # 跳过 LightGBM

产物：
    data/processed/metrics.csv          指标表（报告 5.4 直接引用）
    data/processed/test_pred.parquet    测试集预测（给 backtest 用）
    models/model_<名字>.joblib
    figures/fig_5_4_confusion_<名字>.png

三个必须守住的规矩：
1. 时间切分：前 70% 训练 / 15% 验证 / 最后 15% 测试，测试集只碰一次。
2. 交叉验证用 TimeSeriesSplit(gap=CV_GAP)，gap 覆盖 t+5 标签窗口，禁止 shuffle。
3. 必须报「多数类基线」，否则准确率没有意义。
"""

from __future__ import annotations

import argparse
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import CV_GAP, CV_SPLITS, DATA_PROC, FIGURES, MODELS, SEED
from src import evaluate as ev

warnings.filterwarnings("ignore", category=FutureWarning)

PANEL = DATA_PROC / "panel.parquet"
SENT_COLS = ["sent_mean", "sent_std", "log_posts", "posts_chg5", "sent_ma5", "sent_diff"]
ANN_COLS = ["ann_net", "ann_cnt"]          # 公告事件情绪（8 个月，长窗口的情绪来源）
PRICE_COLS = ["ret_5", "ret_20", "turnover", "amp", "vol_ratio"]


def load_panel() -> pd.DataFrame:
    if not PANEL.exists():
        raise SystemExit("缺 panel.parquet，先跑 python -m src.features")
    df = pd.read_parquet(PANEL) if PANEL.suffix == ".parquet" else pd.read_csv(PANEL)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["symbol"] = df["symbol"].astype(str).str.zfill(6)
    df = df.dropna(subset=["y_next"]).sort_values(["trade_date", "symbol"]).reset_index(drop=True)
    return df


def feature_cols(df: pd.DataFrame) -> list[str]:
    """只保留「非空样本足够多」的特征。

    腾讯源没有换手率、千股千评只有近两个月——这些列会整列 NaN，
    直接喂给 StandardScaler 会报 "Input contains NaN"，所以先筛掉。
    """
    keep = []
    for c in SENT_COLS + ANN_COLS + PRICE_COLS:
        if c not in df.columns:
            continue
        s = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if s.notna().sum() >= max(30, int(0.1 * len(df))):
            keep.append(c)
        else:
            print(f"  [drop] 特征 {c} 非空样本仅 {s.notna().sum()}，剔除")
    return keep


def prep_X(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """数值化 + 去掉 inf，NaN 留给 SimpleImputer。"""
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    return X.replace([np.inf, -np.inf], np.nan)


def _lr():
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=SEED,
            )),
        ]
    )


def make_model(kind: str):
    """返回 (模型, 使用的特征列)。cols 为 None 表示用全部特征。"""
    if kind == "M0_dummy":
        return DummyClassifier(strategy="most_frequent"), []
    if kind == "M1_sent_only":
        return _lr(), SENT_COLS + ANN_COLS      # 情绪 + 事件，不含量价
    if kind == "M2_price_only":
        return _lr(), PRICE_COLS
    if kind == "M3_all_lr":
        return _lr(), None
    if kind == "M4_lgbm":
        try:
            from lightgbm import LGBMClassifier

            return LGBMClassifier(
                n_estimators=300, learning_rate=0.05, num_leaves=15,
                subsample=0.8, colsample_bytree=0.8,
                random_state=SEED, verbosity=-1,
            ), None
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingClassifier

            print("  [note] 没装 lightgbm，用 HistGradientBoosting 代替")
            return HistGradientBoostingClassifier(random_state=SEED), None
    raise ValueError(kind)


def resolve_cols(kind: str, cols_all: list[str], df: pd.DataFrame) -> list[str]:
    _, cols = make_model(kind)
    if cols is None:
        return cols_all
    return [c for c in cols if c in df.columns]


def fit_one(kind, train_df, test_df, cols_all):
    model, _ = make_model(kind)
    cols = resolve_cols(kind, cols_all, train_df)

    if kind == "M0_dummy":
        model.fit(train_df[["trade_date"]], train_df["y_next"])
        return (model, [], model.predict(test_df[["trade_date"]]),
                model.predict_proba(test_df[["trade_date"]]))

    Xtr, Xte = prep_X(train_df, cols), prep_X(test_df, cols)
    model.fit(Xtr, train_df["y_next"].astype(int))
    pred = model.predict(Xte)
    proba = model.predict_proba(Xte) if hasattr(model, "predict_proba") else None
    return model, cols, pred, proba


def cv_score(kind, df, cols_all):
    """时序交叉验证：只在训练+验证段内部做，不碰测试集。

    折数与 gap 按可用交易日数自适应——情绪窗口只有 4 周时，
    固定 5 折 + gap=5 会把训练集吃到没有样本。
    """
    cols = resolve_cols(kind, cols_all, df)
    X = df[["trade_date"]] if kind == "M0_dummy" else prep_X(df, cols)
    y = df["y_next"].astype(int).values

    n_dates = df["trade_date"].nunique()
    splits = int(min(CV_SPLITS, max(2, n_dates // 5)))
    gap = int(min(CV_GAP, max(1, n_dates // 10)))
    if splits < 2:
        return float("nan"), float("nan"), []

    tscv = TimeSeriesSplit(n_splits=splits, gap=gap)
    scores = []
    for tr, va in tscv.split(X):
        model, _ = make_model(kind)
        model.fit(X.iloc[tr], y[tr])
        p = model.predict(X.iloc[va])
        scores.append(ev.metrics_dict(y[va], p)["macro_f1"])
    return float(np.mean(scores)), float(np.std(scores)), scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="跳过 LightGBM")
    ap.add_argument("--sent-window", action="store_true",
                    help="只在有新闻情绪的行上评估（约 4 周），检验情绪的增量")
    args = ap.parse_args()

    df = load_panel()
    if args.sent_window:
        before = len(df)
        df = df[df["sent_mean"].notna()].copy()
        print(f"[情绪窗口] 只保留有新闻情绪的行：{before:,} → {len(df):,}，"
              f"{df['trade_date'].nunique()} 个交易日")
        if len(df) < 100:
            raise SystemExit("情绪窗口样本太少（<100），先确认新闻是否抓全")
    cols_all = feature_cols(df)
    print(f"面板 {len(df):,} 行 × {len(cols_all)} 个可用特征，"
          f"{df['symbol'].nunique()} 只，{df['trade_date'].min().date()} ~ {df['trade_date'].max().date()}")
    print(f"可用特征：{cols_all}")
    print(f"标签分布：{df['y_next'].value_counts().sort_index().to_dict()}")

    dates = np.array(sorted(df["trade_date"].unique()))
    n = len(dates)
    i_tr, i_va = int(n * 0.70), int(n * 0.85)
    tr = df[df["trade_date"].isin(dates[:i_tr])]
    va = df[df["trade_date"].isin(dates[i_tr:i_va])]
    te = df[df["trade_date"].isin(dates[i_va:])]
    print(f"时间切分：训练 {len(tr)} / 验证 {len(va)} / 测试 {len(te)}"
          f"（测试集 {dates[i_va]} ~ {dates[-1]}）")

    kinds = ["M0_dummy", "M1_sent_only", "M2_price_only", "M3_all_lr"]
    if not args.fast:
        kinds.append("M4_lgbm")

    rows, preds = [], {}
    for kind in kinds:
        print(f"\n{'='*60}\n{kind}\n{'='*60}")

        cols_k = resolve_cols(kind, cols_all, df)
        if kind != "M0_dummy" and not cols_k:
            print(f"  [skip] {kind} 没有可用特征（可能是数据还没抓全），跳过")
            continue

        mean_f1, std_f1, _ = cv_score(kind, pd.concat([tr, va]), cols_all)
        print(f"  时序CV 宏F1 = {mean_f1:.3f} ± {std_f1:.3f}（{CV_SPLITS} 折，gap={CV_GAP}）")

        model, cols, pred, proba = fit_one(kind, tr, te, cols_all)
        m = ev.print_report(f"{kind} · 测试集", te["y_next"].astype(int), pred, proba)
        m.update({"model": kind, "cv_macro_f1_mean": round(mean_f1, 4),
                  "cv_macro_f1_std": round(std_f1, 4), "n_features": len(cols)})
        rows.append(m)

        if proba is not None and proba.shape[1] == 3:
            preds[kind] = te[["symbol", "trade_date", "ret_1_fwd", "y_next"]].copy()
            preds[kind]["p_down"] = proba[:, 0]
            preds[kind]["p_flat"] = proba[:, 1]
            preds[kind]["p_up"] = proba[:, 2]
            try:
                ev.group_returns(te, proba[:, 2], FIGURES / f"fig_5_4_group_{kind}.png")
            except Exception as e:               # noqa: BLE001
                print(f"  [warn] 分组收益图失败：{e}")

        ev.plot_confusion(ev.confusion(te["y_next"].astype(int), pred),
                          FIGURES / f"fig_5_4_confusion_{kind}.png", title=kind)
        joblib.dump(model, MODELS / f"model_{kind}.joblib")

    table = ev.save_metrics(rows, DATA_PROC / "metrics.csv")
    print("\n" + "=" * 60)
    print(table[["model", "macro_f1", "balanced_acc", "accuracy",
                 "cv_macro_f1_mean", "cv_macro_f1_std"]].to_string(index=False))

    best = table.sort_values("macro_f1", ascending=False).iloc[0]["model"]
    print(f"\n最佳模型：{best}")

    if preds:
        allp = pd.concat([v.assign(model=k) for k, v in preds.items()], ignore_index=True)
        out = DATA_PROC / "test_pred.parquet"
        try:
            allp.to_parquet(out, index=False)
        except Exception:                        # noqa: BLE001
            out = out.with_suffix(".csv")
            allp.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"测试集预测已保存：{out}")


if __name__ == "__main__":
    main()
