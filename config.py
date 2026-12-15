"""Shared project settings. Team-confirmed dates and stocks can be loaded here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
D2 = ROOT / "data/d2"
SEED = 42
STOCK_POOL: tuple[str, ...] = ()
START_DATE: str | None = None
END_DATE: str | None = None
ADJUST = "qfq"
TIME_ZONE = "Asia/Shanghai"
PROBE_SYMBOL = "600519"
PROBE_START = "20260901"
PROBE_END = "20260930"

LABEL_SETS = {
    "eastmoney_guba_title": "HikasaHana/eastmoney_guba_title",
    "guba_eastmoney": "Fearao/guba_eastmoney",
}
