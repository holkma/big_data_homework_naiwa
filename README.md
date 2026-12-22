# 市场情绪调查 · 李同学B

本项目侧重 **数据收集与整理**，研究沪深 60 只股票的次日收益方向。正式方案采用巨潮公告约 8 个月的事件窗口和新浪新闻约 4 周的情绪窗口。 [正式配置](model/config.py) · [D5 换源记录](report/D5完成度.md)

| 文件 | 用途 |
| --- | --- |
| `config.py`、`src/timeutil.py` | 研究参数与统一交易日函数 |
| [notebook.ipynb](notebook.ipynb)、`src/d2.py` | 可运行附件，包含数据源读取（单元 0、1）、试采统计和模型交接（单元 13） |
| `src/spider.py`、`src/storage.py` | 逐页保存、限速、断点续抓、原始 schema 及采集日志 |
| `src/coverage.py` | 按完整股票 × 交易日计算 D5 指标 |
| `src/public_bars.py`、`src/emotion_panel.py` | 公开前复权行情、千股千评历史字段与来源记录 |
| `src/index_fallback.py` | 离线核对公开论文的指数级情绪与行情附表 |
| `src/model_io.py` | 模型的保存、重载和单条推理 |
| [D2 实测记录](report/D2验证.md) | 来源、实际结果以及待补项 |
| [公开数据补充验证](report/公开数据补充验证.md) | 半年样本覆盖、历史分页边界和公开降级数据 |
| [数据字典](report/数据字典.md) | 样本缺失率与正式表字段契约 |
| `report/第3章.md`、`report/第5.1节.md`、`report/第5.5节.md` | 报告初稿 |

最终 Notebook 已汇入清洗、训练和评估。新闻发布时间复核与次日重新评估使用新目录，组内原始数据和过往指标可独立追溯。

### 次日复核

在 `model/` 下运行以下命令。列表页按 `股票代码_页码.html` 保存，`--from-html` 仅纳入有明确时分的记录。也可提供时间含时区、字段为 `url,title_raw,ts` 的核实 CSV。新采集可用 `python -m src.news --all --output-dir data/new_batch` 独立保存列表 HTML、日志与断点。代码按原链接和原题名核实，同一键出现多个候选时间时计入未核实。数据目录不入库。

```powershell
python -m src.recover_news_times data/source_batch/processed/posts_scored.parquet results/next_day_recheck/verified_sina_times.json data/recheck/posts_scored.parquet --from-manifest
python -m src.recheck_next_day data/source_batch data/recheck/posts_scored.parquet data/recheck/next_day
python -m src.backtest --model M3_all_lr --predictions data/recheck/next_day/sent_window/test_pred.parquet --output-dir data/recheck/next_day/backtest
```

组内同批数据包解到 `model/data/source_batch/`。时间清单记录需保留的行号、核实时间和原始打分表指纹，因此复算不依赖重新抓取。若本机只想查看正式结果，可直接运行 Notebook 读取已发布的表。

每次使用新结果目录，保存恢复覆盖、时序切分及模型指标。交叉验证按整日分折，训练标签须在验证或测试段开始前可得。原始解析批次的统计只供对照。 [解析与验证记录](report/D5完成度.md)

## 本地运行

在仓库根目录安装依赖并测试。用这个环境作为 Jupyter 的 Python 内核，打开 `notebook.ipynb` 后重启内核并运行全部单元。

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt ipykernel
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

新克隆可离线读入附带的论文数据摘录，查看 D2 和 D5 的实测汇总。若要重跑原始数据读取，先联网执行下面的命令。股吧列表会随时间变化，重跑会采到当时可取的样本。`data/` 内的采集缓存由 Git 忽略。

```powershell
.venv/Scripts/python.exe -m src.d2 labels posts calendar
.venv/Scripts/python.exe -m src.d2 bars_backup
```

也可运行 `python -m src.d2 bars` 试用 AKShare。Windows 拦截原生依赖时，在允许加载依赖的环境复测。`bars_backup` 读取腾讯财经小样本，两套行情的字段和单位须分别核验。

原数据科学项目本机可继续复用上一级 `.venv` 和本目录的 `.deps/`。在 PowerShell 中设置 `$env:PYTHONPATH = (Resolve-Path .deps).Path`，再运行 `../.venv/Scripts/python.exe -m unittest discover -s tests -v`。

复跑试采时使用同样的批次名、股票与日期。新版列表内容随时变化，重新抽样使用新的批次名。每个批次由一人顺序执行，以免两台机器重复发请求。提供的日期参数是北京时间自然日的发帖过滤区间。正式采集前，组里应同时确定交易日统计窗口、开头需回看的发帖日期和最晚计入的时点。

```powershell
.venv/Scripts/python.exe -m src.spider --batch new-probe-600519 --symbols 600519 --start 2026-11-13 --end 2026-12-12 --pages 2
.venv/Scripts/python.exe -m src.coverage data/raw/new-probe-600519
.venv/Scripts/python.exe -m src.storage data/raw/new-probe-600519 data/raw/new-probe-600519/posts_raw.parquet
```

第一个命令将原始页落到批次目录，运行日志包含每次尝试的状态、条数和耗时。原始页写入后保留。翻页位置随新帖更新可能移动，正式产出前应让马同学检查重复及覆盖。第二个命令的分母含没有帖子或未采到帖子的股票日。采样报告仅用于验证流程，D5 裁决使用正式范围与批次。第三个命令把批次合并为组内约定的八列 Parquet。正式批次完成后可将其输出到 `data/raw/posts_raw.parquet`，已有同名文件时应使用新版本路径。

补充的公开数据保存在 `data/d2/public/`。这批样本使用试验股票和区间。

```powershell
.venv/Scripts/python.exe -m src.public_bars --symbol sh600519 --start 2026-06-12 --end 2026-12-12
.venv/Scripts/python.exe -m src.emotion_panel --symbol 600519
.venv/Scripts/python.exe -m src.index_fallback
```

第三个命令从本地的论文 S1 ZIP 读取，原始附件下载地址见公开数据补充验证。Notebook 单元 13 的示例用固定返回值验证接线。正式运行时传入建模同学提供的已拟合 Pipeline、训练列序、目标和训练截止日。只加载项目组生成的可信 joblib 文件。

---

## 模型与分析（卢同学 · 数据科学家）· 新增于 2026-12-17

新增 `model/` 目录：情绪分类器、特征与泄漏自检、M0–M3 时序验证、多空回测、公告事件研究。

**主要结果**

- 情绪分类器：训练 12,456 条，测试去除 17 条与训练集相同的标题后保留 3,097 条，宏 F1 0.628，平衡准确率 0.633。
- 公告事件研究：同一方向、股票和事件日合并后，38 个利空股票日的平均次日超额收益为 −0.723%，双侧 p = 0.0837。 [复核结果](model/results/next_day_recheck/event_study_stock_day.csv)
- 新闻短窗中，M3 三分类宏平均 AUC 为 0.582，M2 为 0.583，宏 F1 分别为 0.408 与 0.393。短窗测试集只有 3 个交易日、43 个股票日，估计对日期划分与样本覆盖敏感，不足以确认新闻情绪有稳定增量。 [复核结果](model/results/next_day_recheck/summary.json)
- 回测：测试集只有 3 个交易日，无统计意义，只作流程演示

**设计调整（相对本 README 上面写的数据工程阶段）**

- 股票池扩到 **60 只**；窗口改为**双窗口**：公告 8 个月（事件线）+ 新闻 4 周（情绪线）
- 文本来源为 **巨潮公告 + 新浪个股新闻**；股吧只给几天（李同学B测第 6 页空，我们测第 10 页起返回 0 行），不做长历史
- 详见 `model/README.md` 与 `model/RESULTS.md`（统稿唯一口径）

**12-20 更正**：巨潮 `searchkey` 是模糊搜索，会混入别家公司公告（实测 13.6%）。已按 `sec_name` 核对过滤；上面报告了按股票日合并的复核结果。
