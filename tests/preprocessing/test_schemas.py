import pandas as pd
import pytest

from fxstable.contracts import ContractError, Table
from fxstable.preprocessing import schemas
from fxstable.preprocessing.schemas import FX_DAILY

SILVER = [table for table in vars(schemas).values() if isinstance(table, Table) and table.columns]


def test_conform_orders_columns_and_casts_types() -> None:
    frame = pd.DataFrame({column: [1] for column in reversed(list(FX_DAILY.columns))})
    frame["jump"] = [0]
    out = FX_DAILY.conform(frame)
    assert list(out.columns) == list(FX_DAILY.columns)
    assert str(out["close"].dtype) == "float64"
    assert str(out["jump"].dtype) == "bool"


def test_conform_fails_loudly_on_missing_columns() -> None:
    with pytest.raises(ContractError, match="close"):
        FX_DAILY.conform(pd.DataFrame({"pair": ["USDTRY"]}))


@pytest.mark.parametrize("table", SILVER, ids=lambda table: table.name)
def test_every_silver_contract_is_consistent(table: Table) -> None:
    assert {*table.key, *table.moments} <= set(table.columns)
    out = table.empty()
    assert out.empty
    assert table.violations(out) == []
