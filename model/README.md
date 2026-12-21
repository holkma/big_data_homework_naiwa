# 模型与分析 · 数据科学家（卢同学）

> 这是「市场情绪调查」项目里**数据科学家**负责的一段：情绪分类器、特征与泄漏自检、M0–M3 时序验证、多空回测、公告事件研究。
> 想直接看结果和口径 → [RESULTS.md](RESULTS.md)；想跑 → 本文。

---

## 做了什么

| 模块 | 作用 |
|---|---|
| `src/emotion_model.py` | 情绪分类器（TF-IDF + LogisticRegression，处理中性类塌陷）；`--score` 给新闻标题打情绪分 |
| `src/features.py` | 面板合并 + 标签构造 + **泄漏自检**（结构性检查 + 因果截断检查） |
| `src/train.py` | M0–M3 对比 + `TimeSeriesSplit(gap=5)` 时序验证 |
| `src/evaluate.py` | 指标（宏 F1 / 平衡准确率 / AUC / 混淆矩阵 / 分组收益） |
| `src/backtest.py` | 多空回测（扣双边 0.2%） |
| `src/event_study.py` | 公告事件研究（8 个月长窗口） |

数据层（公告、新闻、行情抓取）在仓库根的 `src/`，由数据工程（李同学B）提供；本目录的 `announce.py` / `news.py` / `market.py` 是同一条链路的可运行版本，用来保证独立复现。

---

## 结果摘要

| 项 | 结果 |
|---|---|
| 情绪分类器 | 宏 F1 **0.630** / 平衡准确率 0.634 / 中性类 recall **0.604**（没有塌陷） |
| 公告事件研究（8 个月，**2,373 条公告、57 只**，已剔除 13.6% 的公司名错配） | **利空** 45 条 → 次日超额收益 **−0.773%**，**t = −2.17**（5% 显著）；利好 231 条 → +0.147%，t = 0.97（不显著） |
| 情绪预测（4 周，327 个股票日） | M3 AUC **0.638** vs 量价基线 M2 0.630；宏 F1 0.443 vs 0.444；时序 CV 0.263 vs 0.323 → **情绪只有极弱的排序信息，没有稳定增量** |
| 回测 | 测试集只有 3 个交易日 → 无统计意义，只能当流程演示 |

数据规模：公告抓取 2,784 条 / 59 只 → 公司名核对后 **2,406 条 / 57 只**（2026-04 ~ 12）；新闻 14,554 条 / 53 只（2026-11-14 ~ 12-11）；行情 10,320 行 / 60 只；面板 10,320 行 × 36 列。

> 12-20 更正：巨潮 `searchkey` 是模糊搜索，会返回别家公司公告（实测错配 13.6%）。已按 `sec_name` 核对过滤并重跑全部数字。

**双窗口设计**：公告用 8 个月（事件研究），新闻用 4 周（情绪预测）。因为股吧只能翻几天（李同学B测到第 6 页就空，我们测到第 10 页起返回 0 行），所以不做长历史。

---

## 怎么跑

```bash
cd model
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

我们实际用 uv 建的环境（等价）：

```bash
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### 先跑不依赖数据的自检（30 秒）

```bash
python -m pytest tests -q                     # 6 passed
python -m src.features --demo                 # 泄漏检查器：通过
python -m src.features --demo --plant-leak    # 故意埋未来函数：必须报错！
```

**最后一条必须显示「发现 1 个问题 ❌」**。如果它也显示通过，说明检查器是假的，别往下走。

### 数据 → 模型（按顺序）

```bash
python run_all.py --quick                  # 数据层验通（或 run_all.py 全量，约 1.5 小时）
python -m src.emotion_model                # 训练情绪分类器 → models/emotion_clf.joblib
python -m src.emotion_model --score        # 给新闻打分 → data/processed/posts_scored.parquet
python -m src.features                     # 面板 + 泄漏自检 → panel.parquet
python -m src.train --fast --sent-window   # 情绪窗口（主表）→ metrics.csv
python -m src.train --fast                 # 全窗口（稳健性），会覆盖 metrics.csv
python -m src.backtest --model M3_all_lr   # 回测
python -m src.event_study                  # 公告事件研究
```

---

## 目录

```
model/
├── config.py            60 只股票池 / 双窗口 / 数据源 / 事件词典
├── run_all.py           一键数据层 + 数据体检表
├── requirements.txt
├── README.md            ← 本文件
├── RESULTS.md           结果与口径（统稿唯一口径）
├── 操作说明_详细.md       更详细的运行手册 + 报错对照表
├── src/                 14 个模块
├── tests/test_timeutil.py
└── results/
    ├── metrics_sentwindow.csv   ← 主表（情绪窗口）
    ├── metrics_fullwindow.csv   ← 稳健性（全窗口）
    ├── event_study.csv
    ├── metrics_emotion.json
    ├── backtest_*.csv
    └── figures/*.png            （12 张）
```

---

## 已知局限（要照实写）

- 情绪窗口只有 **327 个股票日 / 19 个交易日**，测试集 3 天 → 结论是「小样本验证」。
- 新闻情绪偏正（正 60.8%）：媒体语气 vs 股吧口语的跨域偏移。
- **t = −2.17 在 5% 水平显著，但只有 45 条利空公告**；事件研究是单变量，是相关不是因果。
- 公告公司名错配 13.6%，已按 sec_name 过滤并重算。
- 覆盖 28.7%，**未达到原定 D5 门槛 80%**（如实写进报告）。
- 千股千评只有近 2 个月（2026-10-13 起），发布时点未核实。

---

## 数据不入库

`data/`、`.venv/`、`.hf/`、`__pycache__` 都在 `.gitignore` 里。要复现就按上面顺序重跑。
`results/` 里放的是要引用的指标表和图的快照。
