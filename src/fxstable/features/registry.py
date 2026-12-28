"""Rejestr grup cech: dekorator, wymagane kolumny panelu i rozwijanie zestawów."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from fxstable.features.settings import FeaturesConfig

GroupFn = Callable[[pd.DataFrame, "FeaturesConfig"], pd.DataFrame]


class FeatureError(ValueError):
    """Błąd definicji cech lub brak danych wejściowych w panelu."""


@dataclass(frozen=True)
class GroupSpec:
    name: str
    fn: GroupFn
    requires: tuple[str, ...]  # kolumny panelu wymagane dla każdej waluty
    description: str


_REGISTRY: dict[str, GroupSpec] = {}


def feature_group(name: str, *, requires: tuple[str, ...] = ()) -> Callable[[GroupFn], GroupFn]:
    """Rejestruje grupę. Funkcja dostaje panel jednej waluty (wiersze = dni z kursem)
    i zwraca kolumny `<grupa>_<cecha>`; wolno jej używać wyłącznie operacji wstecznych."""

    def register(fn: GroupFn) -> GroupFn:
        if name in _REGISTRY:
            raise FeatureError(f"grupa {name} jest już zarejestrowana")
        doc = (fn.__doc__ or "").strip().splitlines()
        _REGISTRY[name] = GroupSpec(name, fn, requires, doc[0] if doc else "")
        return fn

    return register


def registered() -> dict[str, GroupSpec]:
    importlib.import_module("fxstable.features.groups")  # rejestracja przez import
    return dict(_REGISTRY)


def resolve(
    groups: Mapping[str, Sequence[str]], name: str, _trail: tuple[str, ...] = ()
) -> list[str]:
    """Rozwija zestaw (np. model_b) do uporządkowanej listy grup bazowych, bez powtórzeń."""
    if name in _trail:
        raise FeatureError(f"cykl w groups: {' -> '.join((*_trail, name))}")
    known = registered()
    out: list[str] = []
    for item in groups[name]:
        if item in groups:
            expanded = resolve(groups, item, (*_trail, name))
        elif item in known:
            expanded = [item]
        else:
            raise FeatureError(f"groups.{name}: nieznana grupa {item!r}; dostępne: {sorted(known)}")
        out += [g for g in expanded if g not in out]
    return out
