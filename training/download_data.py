"""Download UCI Bank Marketing (bank-additional-full) and split it chronologically.

Output:
- data/historical.parquet: first 80 % of the rows (May 2008 onwards). Used to train and test.
- data/production_stream.parquet: last 20 % of the rows (up to Nov 2010). Never used to train:
  it plays the role of the future production traffic in the /metrics simulation.

Usage: uv run python -m training.download_data
"""

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from mylib.preprocessing import clean_raw

UCI_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
CSV_NAME = "bank-additional-full.csv"
PRODUCTION_FRACTION = 0.20
DATA_DIR = Path("data")


def find_csv(zip_bytes: bytes, name: str = CSV_NAME) -> bytes:
    """Return the bytes of `name`, looking inside nested zips (the UCI zip contains zips)."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for member in zf.namelist():
            if member.endswith(name):
                return zf.read(member)
        for member in zf.namelist():
            if member.endswith(".zip"):
                try:
                    return find_csv(zf.read(member), name)
                except FileNotFoundError:
                    continue
    raise FileNotFoundError(f"{name} not found in the zip")


def split_chronological(
    df: pd.DataFrame, production_fraction: float = PRODUCTION_FRACTION
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The file is ordered by date, so the last rows are the most recent ones."""
    cut = int(round(len(df) * (1 - production_fraction)))
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)


def main(url: str = UCI_URL, data_dir: Path = DATA_DIR) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        csv_bytes = find_csv(response.read())
    raw = pd.read_csv(io.BytesIO(csv_bytes), sep=";")
    df = clean_raw(raw)
    historical, stream = split_chronological(df)
    historical.to_parquet(data_dir / "historical.parquet", index=False)
    stream.to_parquet(data_dir / "production_stream.parquet", index=False)
    print(f"historical: {len(historical)} rows, positive rate {historical['y'].mean():.3f}")
    print(f"production stream: {len(stream)} rows, positive rate {stream['y'].mean():.3f}")


if __name__ == "__main__":
    main()
