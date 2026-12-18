# 市场情绪调查 · 李佳潼（B）

本仓库的数据工程部分包括 D2/D5 试采、双窗口输入核对、交易日对齐和模型交接。项目侧重 **b. 数据收集与整理**。小组正式的 60 只股票池与公告、新闻双窗口见 [模型配置](model/config.py)。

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

双窗口使用巨潮资讯公告、新浪财经个股新闻和腾讯前复权行情。Notebook 可离线读取三类来源的实际单股摘录，并核对情绪分类器的重载实测。完整采集、训练代码和评估结果见 [模型运行说明](model/README.md)。数据来源和技术说明随对应模块引用。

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

### 双窗口数据和模型核对

在仓库根目录运行 `python -m src.batch_audit model/data`，核对实际导出的公告、新闻、行情和情绪代理。可把 `model/data` 换成组内同批数据目录，它应保留 `raw/` 和 `processed/` 结构。试读证据和正式批次的统计出处见 [数据字典](report/数据字典.md) 和 [D5 换源记录](report/D5完成度.md)。

从修正后的新浪页重新采集历史新闻时，建议使用干净的本地数据目录，避免读到旧的页检查点和新闻导出。公告、行情、标注训练语料和模型产物按各模块的运行说明生成。要复跑情绪模型重载测试，在 `model/` 内使用该目录的依赖运行 `python -m src.emotion_model`，然后执行 `python -m src.handoff`。只加载由组内训练流程生成的可信模型文件。

原数据科学项目本机可继续复用上一级 `.venv` 和本目录的 `.deps/`。在 PowerShell 中设置 `$env:PYTHONPATH = (Resolve-Path .deps).Path`，再运行 `../.venv/Scripts/python.exe -m unittest discover -s tests -v`。

复跑试采时使用同样的批次名、股票与日期。新版列表内容随时变化，重新抽样使用新的批次名。每个批次由一人顺序执行，以免两台机器重复发请求。提供的日期参数是北京时间自然日的发帖过滤区间。正式采集前，组里应同时确定交易日统计窗口、开头需回看的发帖日期和最晚计入的时点。

```powershell
.venv/Scripts/python.exe -m src.spider --batch new-probe-600519 --symbols 600519 --start 2026-11-13 --end 2026-12-12 --pages 2
.venv/Scripts/python.exe -m src.coverage data/raw/new-probe-600519
.venv/Scripts/python.exe -m src.storage data/raw/new-probe-600519 data/raw/new-probe-600519/posts_raw.parquet
```

第一个命令将原始页落到批次目录，运行日志包含每次尝试的状态、条数和耗时。原始页写入后保留。翻页位置随新帖更新可能移动，正式产出前应让马泽文检查重复及覆盖。第二个命令的分母含没有帖子或未采到帖子的股票日。采样报告仅用于验证流程，D5 裁决使用正式范围与批次。第三个命令把批次合并为组内约定的八列 Parquet。正式批次完成后可将其输出到 `data/raw/posts_raw.parquet`，已有同名文件时应使用新版本路径。

补充的公开数据保存在 `data/d2/public/`。这批样本使用试验股票和区间。

```powershell
.venv/Scripts/python.exe -m src.public_bars --symbol sh600519 --start 2026-06-12 --end 2026-12-12
.venv/Scripts/python.exe -m src.emotion_panel --symbol 600519
.venv/Scripts/python.exe -m src.index_fallback
```

第三个命令从本地的论文 S1 ZIP 读取，原始附件下载地址见公开数据补充验证。Notebook 单元 13 的示例用固定返回值验证接线。正式运行时传入建模同学提供的已拟合 Pipeline、训练列序、目标和训练截止日。只加载项目组生成的可信 joblib 文件。

---

## 模型与分析（卢嘉伟 · 数据科学家）· 新增于 2026-12-17

新增 `model/` 目录：情绪分类器、特征与泄漏自检、M0–M3 时序验证、多空回测、公告事件研究。

**主要结果**

- 情绪分类器：宏 F1 **0.630**，平衡准确率 0.634，中性类 recall 0.604（没有塌陷）
- 公告事件研究（8 个月，2,658 条公告 / 59 只）：**利空 53 条 → 次日超额收益 −0.627%，t = −1.96**（接近 5% 显著）；利好 264 条 → +0.129%，t = 0.93（不显著）
- 情绪预测（4 周，327 个股票日）：M3 AUC 0.632 vs 量价基线 0.630，宏 F1 0.424 vs 0.444 → 情绪有微弱排序信息，但没有增量
- 回测：测试集只有 3 个交易日，无统计意义，只作流程演示

**设计调整（相对本 README 上面写的数据工程阶段）**

- 股票池扩到 **60 只**；窗口改为**双窗口**：公告 8 个月（事件线）+ 新闻 4 周（情绪线）
- 文本来源为 **巨潮公告 + 新浪个股新闻**；股吧只给几天（李佳潼测第 6 页空，我们测第 10 页起返回 0 行），不做长历史
- 详见 `model/README.md` 与 `model/RESULTS.md`（统稿唯一口径）
