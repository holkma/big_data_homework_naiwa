# -*- coding: utf-8 -*-
"""情绪分类器：单条帖子标题 → 负 / 中 / 正。

用法（在 code/ 目录下）：
    python -m src.emotion_model                    # 训练 + 评估 + 存模型
    python -m src.emotion_model --save-only        # 只训练存模型，不打图

产物：
    models/emotion_clf.joblib
    models/metrics_emotion.json
    figures/fig_5_3_confusion.png

⚠️ 标签编码有两套，必须显式映射，搞反一次结论就全反：
   公开数据集（HF）：0=负、1=正、2=中
   本项目内部：      0=负、1=中、2=正
"""

from __future__ import annotations

import argparse
import json
import re

import jieba
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from config import DATA_RAW, FIGURES, MODELS, SEED

jieba.setLogLevel(20)
LABEL_NAME = {0: "负", 1: "中", 2: "正"}
LABEL_COL_CANDIDATES = ("label", "labels", "sentiment", "target", "y")
TEXT_COL_CANDIDATES = ("title", "text", "content", "sentence", "post_title")

# 公开数据集 → 本项目编码
MAP_HIKASA = {0: 0, 1: 2, 2: 1}     # 0负→0, 1正→2, 2中→1
MAP_BINARY = {0: 0, 1: 2}           # 二元集：0负→0, 1正→2（若发现反了，改这里）

STOPWORDS = set(
    "的 了 是 在 我 有 和 就 不 人 都 一 一个 上 也 很 到 说 要 去 你 会 着 没有 看 好 "
    "自己 这 那 就 还 把 被 让 给 但 而 与 及 或 呢 吧 啊 吗 呀 哦 嗯 么 什么 怎么".split()
)


def cut(text: str) -> list[str]:
    """jieba 分词 + 金融词保留 + 去停用词。必须是模块级函数，否则 joblib 存不下。"""
    text = re.sub(r"http\S+|@\S+", " ", str(text))
    text = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9%]", " ", text)
    return [w for w in jieba.lcut(text) if w.strip() and w not in STOPWORDS and len(w) > 1]


# ---------------------------------------------------------------- 读数据
def _pick(cols, candidates):
    for c in candidates:
        if c in cols:
            return c
    raise KeyError(f"找不到列，实际列：{list(cols)}")


def _setup_hf_env():
    """把 HuggingFace 的下载地址与缓存指到可用的位置。

    国内直连不通是常态；缓存默认写到系统目录，某些环境只读，所以统一放工程内。
    """
    import os

    from config import HF_CACHE_DIR, HF_ENDPOINT

    os.environ.setdefault("HF_ENDPOINT", HF_ENDPOINT)
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
    os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_DIR / "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(HF_CACHE_DIR / "datasets"))


def load_labeled(verbose: bool = True) -> pd.DataFrame:
    """下载/读取公开标注集，统一成 (text, y) 两列，y 用本项目编码。"""
    _setup_hf_env()
    frames = []

    try:
        from datasets import load_dataset

        ds = load_dataset("HikasaHana/eastmoney_guba_title", split="train")
        df = ds.to_pandas()
        tcol = _pick(df.columns, TEXT_COL_CANDIDATES)
        lcol = _pick(df.columns, LABEL_COL_CANDIDATES)
        df = df[[tcol, lcol]].rename(columns={tcol: "text", lcol: "raw_label"})
        df["raw_label"] = pd.to_numeric(df["raw_label"], errors="coerce")
        df["y"] = df["raw_label"].map(MAP_HIKASA)
        df["src"] = "hikasa"
        if verbose:
            print(f"[hikasa] {len(df):,} 条；原始标签分布 {df['raw_label'].value_counts().to_dict()}")
            for k in sorted(df["raw_label"].dropna().unique()):
                print(f"   raw={int(k)} -> 本项目 {LABEL_NAME.get(MAP_HIKASA.get(int(k), -1), '?')}："
                      f"{df.loc[df.raw_label == k, 'text'].head(2).tolist()}")
        frames.append(df)
    except Exception as e:                          # noqa: BLE001
        print(f"[warn] 下载 hikasa 失败：{type(e).__name__}: {e}")
        print("       可手动下载后放到 data/raw/guba_title.parquet（列：text, label）")

    try:
        from datasets import load_dataset

        ds2 = load_dataset("Fearao/guba_eastmoney", split="train")
        df2 = ds2.to_pandas()
        tcol = _pick(df2.columns, TEXT_COL_CANDIDATES)
        lcol = _pick(df2.columns, LABEL_COL_CANDIDATES)
        df2 = df2[[tcol, lcol]].rename(columns={tcol: "text", lcol: "raw_label"})
        df2["raw_label"] = pd.to_numeric(df2["raw_label"], errors="coerce")
        df2["y"] = df2["raw_label"].map(MAP_BINARY)
        df2["src"] = "binary"
        if verbose:
            print(f"[binary] {len(df2):,} 条；原始标签分布 {df2['raw_label'].value_counts().to_dict()}")
            for k in sorted(df2["raw_label"].dropna().unique()):
                print(f"   raw={int(k)} -> 本项目 {LABEL_NAME.get(MAP_BINARY.get(int(k), -1), '?')}："
                      f"{df2.loc[df2.raw_label == k, 'text'].head(2).tolist()}")
        frames.append(df2)
    except Exception as e:                          # noqa: BLE001
        print(f"[warn] 下载 binary 失败（不影响主流程）：{type(e).__name__}: {e}")

    if not frames:
        raise RuntimeError("两个公开数据集都没拿到，检查网络或手动下载")

    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["y", "text"])
    df["y"] = df["y"].astype(int)
    df["text"] = df["text"].astype(str)
    df = df[df["text"].str.len() >= 2]
    if verbose:
        print(f"\n合计 {len(df):,} 条；本项目编码分布："
              f"{ {LABEL_NAME[k]: v for k, v in df['y'].value_counts().sort_index().items()} }")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- 训练
def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(
                tokenizer=cut,
                preprocessor=None,
                token_pattern=None,
                ngram_range=(1, 2),
                min_df=3,
                max_features=50_000,
                sublinear_tf=True,
            )),
            ("clf", LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",     # 中性类少，必须加权
                random_state=SEED,
            )),
        ]
    )


def train(df: pd.DataFrame, verbose: bool = True):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["y"], test_size=0.2, random_state=SEED, stratify=df["y"]
    )
    n_test_before_filter = len(X_test)
    unique_to_test = ~X_test.isin(X_train)
    X_test, y_test = X_test[unique_to_test], y_test[unique_to_test]
    if y_test.nunique() < 2:
        raise ValueError("剔除与训练集重复的标题后，测试集类别不足")
    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_test)
    macro_f1 = f1_score(y_test, pred, average="macro")
    bal_acc = balanced_accuracy_score(y_test, pred)
    cm = confusion_matrix(y_test, pred, labels=[0, 1, 2])

    if verbose:
        print(f"\n=== 情绪分类器 ===")
        print(f"测试集排除 {n_test_before_filter - len(X_test):,} 条与训练集相同的标题")
        print(f"宏平均 F1 = {macro_f1:.4f}   平衡准确率 = {bal_acc:.4f}")
        print("\n分类报告：")
        print(classification_report(y_test, pred, labels=[0, 1, 2],
                                    target_names=["负", "中", "正"], digits=3, zero_division=0))
        print("混淆矩阵（行=真实，列=预测，顺序 负/中/正）：")
        print(cm)
        if cm[1].sum() > 0 and cm[1, 1] / cm[1].sum() < 0.2:
            print("\n⚠️ 中性类 recall 很低（<0.2）——这就是「中性类塌陷」。三个改法：")
            print("   a) 合并成二分类（涨/非涨），损失一点信息但稳")
            print("   b) 调大中性样本权重（class_weight={0:1,1:2,2:1}）")
            print("   c) 先做三分类、回测时把「中」当空仓信号")

    metrics = {
        "macro_f1": round(float(macro_f1), 4),
        "balanced_accuracy": round(float(bal_acc), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_test_before_filter": n_test_before_filter,
        "n_test_excluded_overlap": n_test_before_filter - len(X_test),
        "confusion_matrix": cm.tolist(),
    }
    return pipe, metrics


def plot_confusion(cm, path):
    from src.plotstyle import setup

    setup()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=200)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1, 2], ["负", "中", "正"])
    ax.set_yticks([0, 1, 2], ["负", "中", "正"])
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    ax.set_title("情绪分类器混淆矩阵", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"图已保存：{path}")


# ---------------------------------------------------------------- 打分
def score(df: pd.DataFrame, text_col: str = "title", model=None) -> pd.DataFrame:
    """给任意带标题的 DataFrame 打情绪分，返回新增 5 列。"""
    if model is None:
        model = joblib.load(MODELS / "emotion_clf.joblib")
    proba = model.predict_proba(df[text_col].astype(str))
    classes = list(model.named_steps["clf"].classes_)

    col_of = {0: "p_neg", 1: "p_neu", 2: "p_pos"}
    out = df.copy()
    for k, col in col_of.items():
        out[col] = proba[:, classes.index(k)] if k in classes else 0.0

    # 三列顺序固定为 neg / neu / pos，argmax 的 0/1/2 正好等于本项目编码
    out["sentiment"] = out[["p_neg", "p_neu", "p_pos"]].values.argmax(axis=1)
    out["score"] = out["p_pos"] - out["p_neg"]
    return out


def score_file(src_stem: str = "news_raw", text_col: str = "title_raw"):
    """给抓到的文本打情绪分，产出 data/processed/posts_scored.parquet。

    features.py 需要 sentiment / score 两列；抓取器不产生这两列，所以这一步是必需的。
    """
    from config import DATA_PROC, DATA_RAW

    df = None
    for base in (DATA_RAW, DATA_PROC):
        for ext in (".parquet", ".csv"):
            p = base / f"{src_stem}{ext}"
            if p.exists():
                df = pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
                break
        if df is not None:
            break
    if df is None:
        raise SystemExit(f"找不到 {src_stem}.parquet/.csv，先跑 python -m src.news --all")

    if text_col not in df.columns:
        raise SystemExit(f"{src_stem} 里没有 {text_col} 列，实际列：{list(df.columns)}")

    model = joblib.load(MODELS / "emotion_clf.joblib")
    out = score(df, text_col=text_col, model=model)

    dist = out["sentiment"].value_counts(normalize=True).sort_index()
    print(f"\n打分明细：{len(out):,} 条")
    for k, v in dist.items():
        print(f"  {LABEL_NAME.get(int(k), k)}: {v:.1%}")
    print(f"  平均情绪分：{out['score'].mean():+.4f}")

    path = DATA_PROC / "posts_scored.parquet"
    try:
        out.to_parquet(path, index=False)
    except Exception:                            # noqa: BLE001
        path = path.with_suffix(".csv")
        out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"已保存：{path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-only", action="store_true")
    ap.add_argument("--score", action="store_true", help="用已训练模型给抓到的文本打分")
    ap.add_argument("--src", default="news_raw", help="要打分的文件名（不含扩展名）")
    args = ap.parse_args()

    if args.score:
        score_file(args.src)
        return

    df = load_labeled()
    pipe, metrics = train(df, verbose=not args.save_only)

    joblib.dump(pipe, MODELS / "emotion_clf.joblib")
    print(f"\n模型已保存：{MODELS / 'emotion_clf.joblib'}")

    (MODELS / "metrics_emotion.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not args.save_only:
        plot_confusion(np.array(metrics["confusion_matrix"]), FIGURES / "fig_5_3_confusion.png")


if __name__ == "__main__":
    # 关键：用包名再导入一次再跑。
    # 直接在这里跑时 cut.__module__ 是 "__main__"，pickle 会把分词函数记成
    # __main__.cut —— 换个入口（如 src.handoff）joblib.load 就报 Can't get attribute 'cut'。
    # 通过 src.emotion_model 这个模块对象执行，pickle 记录的就是 src.emotion_model.cut。
    import src.emotion_model as _pkg

    _pkg.main()
