"""Read and profile the dual-window exports without changing the source files."""

import argparse
import json
from pathlib import Path

import pandas as pd


TABLES = {
    "announcements_raw": ("raw", "ts", ("symbol", "ts", "title_raw")),
    "news_raw": ("raw", "ts", ("symbol", "ts", "title_raw")),
    "bars": ("processed", "trade_date", ("symbol", "trade_date")),
    "comment_panel": ("processed", "trade_date", ("symbol", "trade_date")),
}


def read_export(data_dir: Path, name: str) -> tuple[Path, pd.DataFrame] | None:
    folder, _, _ = TABLES[name]
    stem = data_dir / folder / name
    parquet, csv = stem.with_suffix(".parquet"), stem.with_suffix(".csv")
    if parquet.is_file():
        return parquet, pd.read_parquet(parquet)
    if csv.is_file():
        return csv, pd.read_csv(csv, dtype={"symbol": "string", "ann_id": "string"})
    return None


def profile_export(frame: pd.DataFrame, name: str) -> dict:
    _, date_col, key = TABLES[name]
    missing_keys = set(key) - set(frame.columns)
    if missing_keys:
        raise ValueError(f"{name} is missing required columns: {sorted(missing_keys)}")

    time = pd.to_datetime(frame[date_col], format="mixed", errors="coerce", utc=True)
    time = time.dt.tz_convert("Asia/Shanghai") if date_col == "ts" else time
    result = {
        "rows": len(frame),
        "symbols": int(frame["symbol"].nunique()),
        "first_date": time.min().date().isoformat() if time.notna().any() else None,
        "last_date": time.max().date().isoformat() if time.notna().any() else None,
        "duplicate_keys": int(frame.duplicated(list(key)).sum()),
        "missing": {},
    }
    for column, values in frame.items():
        absent = values.isna()
        if pd.api.types.is_string_dtype(values) or pd.api.types.is_object_dtype(values):
            absent |= values.astype("string").str.strip().eq("").fillna(False)
        if column in {"read_cnt", "comment_cnt"}:
            absent |= pd.to_numeric(values, errors="coerce").eq(-1)
        if column == date_col:
            absent |= time.isna()
        count = int(absent.sum())
        result["missing"][column] = {
            "dtype": str(values.dtype), "count": count, "rate": count / len(frame) if len(frame) else None
        }
    if "ts_guess" in frame:
        guessed = frame["ts_guess"].astype("string").str.lower().isin(["true", "1"])
        result["guessed_timestamps"] = int(guessed.sum())
    if "bar_src" in frame:
        result["bar_sources"] = frame["bar_src"].value_counts().to_dict()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", nargs="?", type=Path, default=Path("model/data"))
    args = parser.parse_args()
    report = {}
    for name in TABLES:
        export = read_export(args.data_dir, name)
        if export is None:
            report[name] = {"status": "missing_file"}
        else:
            path, frame = export
            report[name] = {"file": path.name, **profile_export(frame, name)}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
