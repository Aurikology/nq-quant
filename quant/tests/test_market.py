"""Loading bars from a CSV: the common formats load to the same bars, and anything ambiguous is
refused. A wrong date or zone still gives a plausible-looking backtest, so a guess is the worst case."""

import subprocess
import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest

from quant.market import BarsError, infer_interval, read_csv

REPO = Path(__file__).resolve().parents[2]
ROW = "100,101,99,100.5"


def load(tmp_path, text):
    path = tmp_path / "bars.csv"
    path.write_text(text)
    return read_csv(path)


@pytest.mark.parametrize("header,first,second", [
    ("time", "2024-01-08T14:30:00Z", "2024-01-08T14:31:00Z"),
    ("Time", "2024-01-08 09:30:00-05:00", "2024-01-08 09:31:00-05:00"),
    ("time", "2024-01-08T14:30:00.000Z", "2024-01-08T14:31:00.000Z"),
    ("time", "1704724200", "1704724260"),
    ("time", "1704724200000", "1704724260000"),
    ("timestamp", "1704724200000", "1704724260000"),
    ("date,time", "2024-01-08,14:30:00Z", "2024-01-08,14:31:00Z"),
])
def test_common_formats_load_the_same_bars(tmp_path, header, first, second):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b = load(tmp_path, f"{header},open,high,low,close\n{first},{ROW}\n{second},{ROW}\n")
    assert list(b.index.tz_convert("UTC")) == list(pd.to_datetime(["2024-01-08T14:30Z", "2024-01-08T14:31Z"]))
    assert list(b.iloc[0]) == [100, 101, 99, 100.5, 0]
    assert infer_interval(b) == "1m"


def test_offsets_on_both_sides_of_a_clock_change(tmp_path):
    b = load(tmp_path, f"time,open,high,low,close\n2024-03-08 09:30:00-05:00,{ROW}\n2024-03-11 09:30:00-04:00,{ROW}\n")
    assert [t.strftime("%m-%d %H:%M") for t in b.index] == ["03-08 09:30", "03-11 09:30"]


def test_separate_date_and_time_columns_keep_every_day(tmp_path):
    """The time alone used to be read as that time today, so all but the last day was dropped."""
    with pytest.warns(UserWarning, match="read as UTC"):
        b = load(tmp_path, f"date,time,open,high,low,close\n2024-01-08,14:30:00,{ROW}\n2024-01-09,14:30:00,{ROW}\n")
    assert [str(d) for d in b.index.date] == ["2024-01-08", "2024-01-09"]


def test_times_without_an_offset_warn(tmp_path):
    with pytest.warns(UserWarning, match="no UTC offset"):
        load(tmp_path, f"time,open,high,low,close\n2024-01-08 09:30:00,{ROW}\n")


def test_rows_with_a_blank_price_are_skipped_and_counted(tmp_path):
    with pytest.warns(UserWarning, match="skipped 1 rows"):
        b = load(tmp_path, f"time,open,high,low,close\n1704724200,{ROW}\n1704724260,100,,99,100\n")
    assert len(b) == 1


@pytest.mark.parametrize("text,why", [
    (f"time,open,high,low,close\n01/08/2024 14:30,{ROW}\n", "can't read the time '01/08/2024 14:30'"),
    (f"time,open,high,low,close\n20240108,{ROW}\n", "Is it a date"),
    (f"time,open,high,low,close\n14:30:00,{ROW}\n", "can't read the time"),
    (f"time,open,high,low,close\n2024-13-08T14:30:00Z,{ROW}\n", "bars.csv"),
    (f"2024-01-08T14:30:00Z,{ROW}\n", "first line must name the columns"),
    ("time,open,high,low,close\n1704724200,a,b,c,d\n", "not a number"),
    ("time,open,high,low,close\n", "no bars"),
    ("", "is empty"),
])
def test_unusable_files_say_why(tmp_path, text, why):
    with pytest.raises(BarsError, match=why.replace("?", r"\?")):
        load(tmp_path, text)


@pytest.mark.parametrize("cmd", ["backtest", "judas"])
def test_the_command_line_shows_one_line_not_a_traceback(tmp_path, cmd):
    path = tmp_path / "bars.csv"
    path.write_text(f"time,open,high,low,close\n01/08/2024 14:30,{ROW}\n")
    out = subprocess.run([sys.executable, "-m", "quant", cmd, "--csv", str(path)], cwd=REPO, capture_output=True, text=True)
    assert out.returncode == 1
    assert out.stderr.startswith("error: ") and "Traceback" not in out.stderr
