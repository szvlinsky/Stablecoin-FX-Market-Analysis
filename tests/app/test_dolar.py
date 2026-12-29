import pandas as pd
import pytest

from fxstable.app.dolar import cost_per_dollar, same_direction


def test_fees_can_change_the_cheapest_dollar() -> None:
    prices = {"MEP": 100.0, "USDT": 101.0}
    assert cost_per_dollar(prices, {}).index[0] == "MEP"
    with_fee = cost_per_dollar(prices, {"MEP": 2.0})
    assert with_fee.index[0] == "USDT"
    assert with_fee["MEP"] == pytest.approx(102.0)


def test_only_nights_of_similar_size_are_counted() -> None:
    table = pd.DataFrame({"night": [0.1, -0.2, 1.0, -5.0], "target": [1.0, 1.0, 1.0, -1.0]})
    assert same_direction(table, 0.0) == (1, 2)
    assert same_direction(table, -0.3) == (0, 0)
    assert same_direction(table, 1.0) == (2, 2)
    assert same_direction(table, -8.0) == (2, 2)
