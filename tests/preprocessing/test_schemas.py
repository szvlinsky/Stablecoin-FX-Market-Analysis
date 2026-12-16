import pandas as pd
import pytest

from fxstable.preprocessing.schemas import SCHEMAS, conform, empty
from fxstable.preprocessing.validate import PreprocessingError


def test_conform_orders_columns_and_casts_types() -> None:
    schema = SCHEMAS["fx_daily"]
    frame = pd.DataFrame({column: [1] for column in reversed(schema)})
    frame["jump"] = [0]
    out = conform(frame, "fx_daily")
    assert list(out.columns) == list(schema)
    assert str(out["close"].dtype) == "float64"
    assert str(out["jump"].dtype) == "bool"


def test_conform_fails_loudly_on_missing_columns() -> None:
    with pytest.raises(PreprocessingError, match="close"):
        conform(pd.DataFrame({"pair": ["USDTRY"]}), "fx_daily")


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_empty_tables_keep_the_contract(name: str) -> None:
    out = empty(name)
    assert out.empty
    assert list(out.columns) == list(SCHEMAS[name])
