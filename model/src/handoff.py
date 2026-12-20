# -*- coding: utf-8 -*-
"""模型交接核对：保存 → 重载 → 单条推理的一致性（5.5 部署一节用）。

用法（在 model/ 目录下）：
    python -m src.handoff

读到：
    models/emotion_clf.joblib      已训练的情绪分类器（TF-IDF + LogisticRegression）
    models/metrics_emotion.json    训练时的测试指标
写出：
    ../report/evidence/emotion_roundtrip.json
        结构：{"metrics": {n_train, n_test, macro_f1, balanced_accuracy}, "match": bool, "demo": [...]}

notebook 单元 13（组内共用的 "真实情绪分类器的保存与重载"）会读这个 json。
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent      # model/
MODEL = BASE / "models" / "emotion_clf.joblib"
METRICS = BASE / "models" / "metrics_emotion.json"
OUT = BASE.parent / "report" / "evidence" / "emotion_roundtrip.json"

# 三条演示标题：正 / 负 / 中性各一
DEMO_TITLES = [
    "涨停板封死，明天继续看多",
    "业绩暴雷，明天要跌停了",
    "公司公告：董事会换届选举",
]
LABEL_NAME = {0: "负", 1: "中", 2: "正"}


def run() -> dict:
    model = joblib.load(MODEL)
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    demo = pd.DataFrame({"title": DEMO_TITLES})

    proba_before = model.predict_proba(demo["title"])
    pred_before = model.predict(demo["title"])

    # 落盘 → 重新读回 → 再推理
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "emotion_clf_book.joblib"
        joblib.dump(model, tmp)
        reloaded = joblib.load(tmp)

    proba_after = reloaded.predict_proba(demo["title"])
    pred_after = reloaded.predict(demo["title"])

    match = bool(
        np.array_equal(pred_before, pred_after)
        and np.allclose(proba_before, proba_after, atol=0, rtol=0)
    )
    classes = list(model.named_steps["clf"].classes_)

    out = {
        "metrics": {
            "n_train": int(metrics["n_train"]),
            "n_test": int(metrics["n_test"]),
            "macro_f1": float(metrics["macro_f1"]),
            "balanced_accuracy": float(metrics["balanced_accuracy"]),
        },
        "match": match,
        "demo": [
            {
                "title": t,
                "pred": LABEL_NAME.get(int(p), str(int(p))),
                "proba": {LABEL_NAME.get(int(c), str(c)): round(float(v), 4)
                          for c, v in zip(classes, row)},
            }
            for t, p, row in zip(DEMO_TITLES, pred_before, proba_before)
        ],
        "model": "TF-IDF(1-2gram) + LogisticRegression(class_weight=balanced)",
        "source": "model/models/emotion_clf.joblib",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    r = run()
    print("metrics:", r["metrics"])
    print("重载前后一致:", r["match"])
    for d in r["demo"]:
        print(" ", d["title"], "→", d["pred"], d["proba"])
    print("已写出:", OUT)
