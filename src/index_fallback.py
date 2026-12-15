"""Align the dated index and sentiment CSVs in the public PLOS ONE S1 supplement."""

from zipfile import ZipFile

import pandas as pd

from config import D2


DIRECTORY = D2 / "public" / "sse_paper"


def align_supplement(archive):
    with ZipFile(archive) as bundle:
        with bundle.open("data_en/day_index_19_23_day_en.csv") as source:
            sentiment = pd.read_csv(source, header=None)
        with bundle.open("data_en/sz_1801_2402.csv") as source:
            quotes = pd.read_csv(source, usecols=["date", "close_price", "open_price", "high_price", "low_price"])
    if sentiment.shape[1] != 7:
        raise ValueError("Unexpected number of columns in the sentiment supplement")
    # The supplement has no sentiment header. Preserve column positions explicitly.
    sentiment.columns = ["trade_date", *[f"source_col_{n}" for n in range(2, 8)]]
    quotes = quotes.rename(columns={"date": "trade_date"})
    for name in ("close_price", "open_price", "high_price", "low_price"):
        quotes[name] = pd.to_numeric(quotes[name].str.replace(",", "", regex=False), errors="raise")
    for frame, date_format in ((sentiment, "%Y-%m-%d"), (quotes, "%Y-%m-%d")):
        frame["trade_date"] = pd.to_datetime(frame.trade_date, format=date_format, errors="raise")
        if frame.trade_date.isna().any():
            raise ValueError("Missing date in the supplement")
    joined = sentiment.merge(quotes, on="trade_date", how="inner", validate="one_to_one")
    return joined.sort_values("trade_date").reset_index(drop=True)


if __name__ == "__main__":
    from src.storage import write_parquet

    panel = align_supplement(DIRECTORY / "plos_s1_original.zip")
    write_parquet(panel, DIRECTORY / "sse_joined_by_date.parquet")
    print(len(panel), panel.trade_date.min().date(), panel.trade_date.max().date())
