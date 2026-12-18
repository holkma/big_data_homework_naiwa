# -*- coding: utf-8 -*-
"""全局配置。全组只改这一个文件，别处不许硬编码路径与股票池。"""

from pathlib import Path

# ---------------------------------------------------------------- 路径
BASE = Path(__file__).resolve().parent
DATA_RAW = BASE / "data" / "raw"
DATA_PROC = BASE / "data" / "processed"
DATA_PROBE = BASE / "data" / "probe"
FIGURES = BASE / "figures"
REPORT = BASE / "report"
MODELS = BASE / "models"

for _d in (DATA_RAW, DATA_PROC, DATA_PROBE, FIGURES, REPORT, MODELS):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 双窗口
# 事件研究：公告稀疏但历史长，用 8 个月
EVENT_START = "2026-04-01"
EVENT_END = "2026-12-12"

# 情绪预测：新闻密集但只回溯约 3–4 周，用 4 周
SENT_START = "2026-11-14"
SENT_END = "2026-12-12"

# 兼容旧代码：announce.py 里的 START_DATE/END_DATE 指事件窗口
START_DATE, END_DATE = EVENT_START, EVENT_END

TZ = "Asia/Shanghai"
SEED = 42

# ---------------------------------------------------------------- HuggingFace 下载
# 国内直连 huggingface.co 常常不通，默认走镜像；能直连就改成 https://huggingface.co
HF_ENDPOINT = "https://hf-mirror.com"
HF_CACHE_DIR = BASE / ".hf"          # 缓存放工程内，避免写到只读的系统目录

# ---------------------------------------------------------------- 股票池（60 只，沪深高热度）
STOCK_POOL = {
    # 沪市主板 · 白酒消费
    "600519": "贵州茅台", "600809": "山西汾酒", "600887": "伊利股份",
    "601888": "中国中免", "600009": "上海机场",
    # 沪市主板 · 金融
    "601318": "中国平安", "600036": "招商银行", "601166": "兴业银行",
    "601398": "工商银行", "601288": "农业银行", "600030": "中信证券",
    "601601": "中国太保", "601628": "中国人寿", "601336": "新华保险",
    # 沪市主板 · 能源材料
    "600028": "中国石化", "601857": "中国石油", "601088": "中国神华",
    "601899": "紫金矿业", "600585": "海螺水泥", "600309": "万华化学",
    "600089": "特变电工", "600438": "通威股份",
    # 沪市主板 · 制造与基建
    "601012": "隆基绿能", "601668": "中国建筑", "601390": "中国中铁",
    "600031": "三一重工", "600104": "上汽集团", "600048": "保利发展",
    "600050": "中国联通", "600276": "恒瑞医药", "603259": "药明康德",
    "600900": "长江电力",
    # 科创板
    "688981": "中芯国际", "688111": "金山办公", "688036": "传音控股",
    # 深市主板
    "000858": "五粮液", "000568": "泸州老窖", "000333": "美的集团",
    "000651": "格力电器", "000002": "万科A", "000001": "平安银行",
    "000725": "京东方A", "002304": "洋河股份", "002415": "海康威视",
    "002594": "比亚迪", "002475": "立讯精密", "002027": "分众传媒",
    "002352": "顺丰控股", "002230": "科大讯飞", "002714": "牧原股份",
    "002555": "三七互娱", "002241": "歌尔股份",
    # 创业板
    "300750": "宁德时代", "300760": "迈瑞医疗", "300059": "东方财富",
    "300498": "温氏股份", "300274": "阳光电源", "300124": "汇川技术",
    "603501": "韦尔股份", "603986": "兆易创新",
}

# ---------------------------------------------------------------- 抓取参数
REQUEST_INTERVAL = (1.5, 2.5)   # 每次请求间隔（秒），随机取区间值
MAX_RETRY = 3
RETRY_BACKOFF = 2.0
TIMEOUT = 15
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
MAX_PAGES_PER_STOCK = 40        # 每只股票最多翻多少页
PROBE_PAGES = 3

# ---------------------------------------------------------------- 建模参数
LABEL_UP_THRESHOLD = 0.01       # 次日收益 > +1% 记"涨"
LABEL_DOWN_THRESHOLD = -0.01    # < -1% 记"跌"
CV_SPLITS = 5
CV_GAP = 5                      # 覆盖 t+5 标签窗口，防止重叠泄漏
TRAIN_RATIO, VAL_RATIO = 0.70, 0.15
COST_BOTH_SIDES = 0.002         # 双边交易成本 0.2%

# ---------------------------------------------------------------- 四层数据源
SOURCE_POLICY = "policy"        # 央行政策文件（宏观，月频）
SOURCE_NEWS = "news"            # 新浪个股新闻（媒体，日频，近端 3–4 周）
SOURCE_GUBA = "guba"            # 东财股吧（散户，日频，近端约 1 周）
SOURCE_ANN = "announce"         # 巨潮公告（事件，日频，8 个月）

SOURCES = {
    SOURCE_ANN: {
        "name": "巨潮资讯-公司公告",
        "url": "https://www.cninfo.com.cn/new/hisAnnouncement/query",
        "method": "POST",
        "depth": "约 8 个月",
        "role": "事件研究主数据；用事件规则而非情感模型",
        "window": "EVENT",
    },
    SOURCE_POLICY: {
        "name": "中国人民银行-政策文件",
        "url": "http://www.pbc.gov.cn/tiaofasi/144941/144957/index.html",
        "method": "GET",
        "depth": "2024-11 起",
        "role": "宏观政策情绪（市场级特征）",
        "window": "EVENT",
    },
    SOURCE_NEWS: {
        "name": "新浪财经-个股新闻",
        "url": ("https://vip.stock.finance.sina.com.cn/corp/go.php/"
                "vCB_AllNewsStock/symbol/{prefix}{symbol}.phtml"),
        "method": "GET",
        "depth": "约 3–4 周（约 25 页，一天一页）",
        "role": "媒体语气，日频情绪主序列",
        "window": "SENT",
    },
    SOURCE_GUBA: {
        "name": "东方财富-股吧",
        "url": "https://guba.eastmoney.com/list,{symbol}.html",
        "method": "GET",
        "depth": "最近几天",
        "role": "散户情绪，与新闻做对照",
        "window": "SENT",
    },
}

# 公告事件词典：公告是模板化正式文书，用规则判方向比用情感模型可靠
ANN_EVENT_KEYWORDS = {
    "good": {
        "业绩预增": ["预增", "预盈", "扭亏", "大幅增长"],
        "分红回购": ["分红", "派现", "利润分配", "回购", "增持"],
        "订单中标": ["中标", "签订", "合同", "订单"],
        "资质获批": ["获批", "核准", "批准", "注册证"],
    },
    "bad": {
        "业绩预减": ["预减", "预亏", "亏损", "下滑"],
        "减持质押": ["减持", "质押", "解禁"],
        "诉讼处罚": ["诉讼", "仲裁", "处罚", "立案", "问询", "警示"],
        "风险提示": ["风险提示", "退市", "终止", "失败"],
    },
}

# 统一表列（多源合并后写入 posts_raw）
POSTS_RAW_COLUMNS = [
    "source", "symbol", "ts", "title_raw", "author_hash",
    "read_cnt", "comment_cnt", "page", "crawl_ts",
]


def sina_prefix(symbol: str) -> str:
    """新浪要 sh600519 / sz000858 这种前缀。"""
    if symbol.startswith(("6", "9")):
        return "sh"
    return "sz"
