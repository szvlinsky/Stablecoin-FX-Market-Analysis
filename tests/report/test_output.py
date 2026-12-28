import json
from pathlib import Path

import numpy as np
import pandas as pd

from fxstable.report.output import Output


def test_tables_and_numbers_are_byte_for_byte_repeatable(tmp_path: Path) -> None:
    contents = []
    for name in ("one", "two"):
        out = Output(tmp_path / name)
        out.table("t", pd.DataFrame({"R²": [0.126, np.nan], "n": [3, 1200]}))
        out.quote("sekcja", {"R²": (np.float64(0.126), 2), "brak": (np.nan, 2)})
        out.quote("sekcja", {"minus zero": (-0.001, 2)})
        path = out.save_numbers()
        contents.append((path.read_bytes(), (out.folder / "tables" / "t.csv").read_bytes()))
    assert contents[0] == contents[1]
    numbers, table = contents[0]
    assert json.loads(numbers) == {"sekcja": {"R²": 0.13, "brak": None, "minus zero": 0.0}}
    assert b"\r" not in numbers + table
    assert table.decode("utf-8-sig").splitlines() == ["R²;n", "0,13;3", "–;1 200"]
