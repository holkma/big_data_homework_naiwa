# -*- coding: utf-8 -*-
"""评估指标与图。train.py 与 backtest.py 都调用这里，避免各写一套口径。"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

LABELS = [0, 1, 2]
NAMES = ["跌", "平", "涨"]


def metrics_dict(y_true, y_pred, y_proba=None) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    out = {
        "n": int(len(y_true)),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "balanced_acc": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "accuracy": round(float((y_true == y_pred).mean()), 4),
    }
    rep = classification_report(
        y_true, y_pred, labels=LABELS, target_names=NAMES, output_dict=True, zero_division=0
    )
    for k in NAMES:
        out[f"recall_{k}"] = round(float(rep[k]["recall"]), 4)

    if y_proba is not None:
        try:
            out["auc_ovr"] = round(
                float(roc_auc_score(y_true, y_proba, multi_class="ovr", labels=LABELS)), 4
            )
        except Exception:                        # noqa: BLE001
            out["auc_ovr"] = None
    return out


def confusion(y_true, y_pred) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=LABELS)


def print_report(name: str, y_true, y_pred, y_proba=None):
    m = metrics_dict(y_true, y_pred, y_proba)
    print(f"\n--- {name} ---")
    print(f"  宏F1={m['macro_f1']:.3f}  平衡准确率={m['balanced_acc']:.3f}  "
          f"准确率={m['accuracy']:.3f}  AUC={m.get('auc_ovr')}")
    print(f"  各类召回：跌 {m['recall_跌']:.2f} / 平 {m['recall_平']:.2f} / 涨 {m['recall_涨']:.2f}")
    print("  混淆矩阵（行=真实，列=预测）：")
    print(confusion(y_true, y_pred))
    return m


def plot_confusion(cm, path, title="混淆矩阵"):
    from src.plotstyle import setup

    setup()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=200)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(LABELS, NAMES)
    ax.set_yticks(LABELS, NAMES)
    ax.set_xlabel("预测")
    ax.set_ylabel("真实", labelpad=12)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"  图已保存：{path}")


def group_returns(df: pd.DataFrame, proba_up, path=None, n_group: int = 5):
    """按「涨」的概率分 N 组，看各组次日平均收益是否单调——策略关心的是排序。"""
    d = df.copy()
    d["p_up"] = np.asarray(proba_up)
    d = d.dropna(subset=["p_up", "ret_1_fwd"])

    d["grp"] = d.groupby("trade_date", observed=True)["p_up"].transform(
        lambda s: pd.qcut(s.rank(method="first"), n_group, labels=False, duplicates="drop")
    )
    g = d.groupby("grp", observed=True)["ret_1_fwd"].agg(["mean", "count"])
    g["mean_pct"] = (g["mean"] * 100).round(3)
    print("\n  分组次日收益（按 p_up 从低到高）：")
    print(g[["mean_pct", "count"]].to_string())

    if path is not None:
        from src.plotstyle import setup

        setup()
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=200)
        ax.bar(g.index.astype(str), g["mean_pct"],
               color=["#c0504d"] + ["#9bbb59"] * (len(g) - 2) + ["#4f81bd"])
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel("情绪/概率分组（低 → 高）")
        ax.set_ylabel("次日平均收益 (%)")
        ax.set_title("分组收益单调性", fontsize=10)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        print(f"  图已保存：{path}")
    return g


def save_metrics(rows: list[dict], path):
    df = pd.DataFrame(rows)
    try:
        df.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"\n指标表已保存：{path}")
    except Exception as e:                       # noqa: BLE001
        print(f"[warn] 指标表保存失败：{e}")
    return df


def dump_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
