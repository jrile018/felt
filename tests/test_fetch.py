import io
import zipfile

import pytest

from impact.fetch import daily_archive_url, extract_trades_csv


def test_daily_archive_url_matches_binance_archive_layout():
    url = daily_archive_url("BTCUSDT", "2024-01-15")

    assert url == (
        "https://data.binance.vision/data/spot/daily/aggTrades/"
        "BTCUSDT/BTCUSDT-aggTrades-2024-01-15.zip"
    )


def test_extract_trades_csv_writes_the_zipped_csv_to_dest_dir(tmp_path):
    inner_content = b"1,100.5,0.01,1,1,1700000000000,True\n"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("BTCUSDT-aggTrades-2024-01-15.csv", inner_content)

    dest_path = extract_trades_csv(
        buffer.getvalue(), tmp_path, symbol="BTCUSDT", date="2024-01-15"
    )

    assert dest_path == tmp_path / "BTCUSDT-aggTrades-2024-01-15.csv"
    assert dest_path.read_bytes() == inner_content


def test_extract_trades_csv_rejects_archive_with_unexpected_file_count(tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a.csv", b"1\n")
        archive.writestr("b.csv", b"2\n")

    with pytest.raises(ValueError, match="expected exactly one file"):
        extract_trades_csv(
            buffer.getvalue(), tmp_path, symbol="BTCUSDT", date="2024-01-15"
        )


def test_extract_trades_csv_rejects_path_traversal_in_symbol_or_date(tmp_path):
    with pytest.raises(ValueError, match="invalid characters"):
        extract_trades_csv(b"", tmp_path, symbol="../etc", date="2024-01-15")

    with pytest.raises(ValueError, match="invalid characters"):
        extract_trades_csv(b"", tmp_path, symbol="BTCUSDT", date="../../2024-01-15")
