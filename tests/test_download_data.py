import io
import zipfile

import pandas as pd
import pytest

from training.download_data import find_csv, main, split_chronological


def _zip(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buffer.getvalue()


def test_find_csv_inside_nested_zip():
    inner = _zip({"bank-additional/bank-additional-full.csv": b"a;b\n1;2\n"})
    outer = _zip({"bank.zip": _zip({"bank-full.csv": b"x"}), "bank-additional.zip": inner})
    assert find_csv(outer) == b"a;b\n1;2\n"


def test_find_csv_missing_raises():
    with pytest.raises(FileNotFoundError):
        find_csv(_zip({"other.csv": b"x"}))


def test_split_chronological_keeps_order():
    df = pd.DataFrame({"i": range(10)})
    historical, stream = split_chronological(df, 0.2)
    assert list(historical["i"]) == list(range(8))
    assert list(stream["i"]) == [8, 9]


def test_main_writes_both_parquets(tmp_path, raw_df):
    csv = raw_df.to_csv(sep=";", index=False).encode()
    zip_path = tmp_path / "bank.zip"
    zip_path.write_bytes(_zip({"bank-additional.zip": _zip({"bank-additional-full.csv": csv})}))
    main(url=zip_path.as_uri(), data_dir=tmp_path / "data")
    historical = pd.read_parquet(tmp_path / "data" / "historical.parquet")
    stream = pd.read_parquet(tmp_path / "data" / "production_stream.parquet")
    assert len(historical) + len(stream) == len(raw_df)
    assert len(stream) == round(0.2 * len(raw_df))
