from pathlib import Path

import pytest

from fxstable.app.data import MISSING
from fxstable.config import PROJECT_ROOT, load_settings
from fxstable.report.inputs import Inputs


def test_app_without_data_says_what_to_do(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    streamlit = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    empty = Inputs(load_settings(), tmp_path, tmp_path, tmp_path)
    monkeypatch.setattr("fxstable.app.data.load_inputs", lambda: empty)
    streamlit.cache_resource.clear()
    page = AppTest.from_file(str(PROJECT_ROOT / "src/fxstable/app/dashboard.py")).run()
    assert [error.value for error in page.error] == [MISSING]
    assert not page.exception
    streamlit.cache_resource.clear()
