from pathlib import Path
from typing import cast

import pytest

from fxstable.features.registry import FeatureError
from fxstable.report import build
from fxstable.report.inputs import Inputs


def test_partial_report_does_not_overwrite_the_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    done: list[str] = []
    fake = {name: lambda data, out, name=name: done.append(name) for name in ("a", "b")}
    monkeypatch.setattr(build, "SECTIONS", fake)
    data = cast(Inputs, None)
    build.build_report(data, tmp_path, ["b"])
    assert done == ["b"] and not (tmp_path / "numbers.json").exists()
    build.build_report(data, tmp_path)
    assert done == ["b", "a", "b"] and (tmp_path / "numbers.json").exists()
    with pytest.raises(FeatureError, match="nieznane sekcje"):
        build.build_report(data, tmp_path, ["c"])
