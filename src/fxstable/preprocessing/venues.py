"""Fakty o giełdach: stałe w kodzie, nie parametry badania (rzadko się zmieniają)."""

from __future__ import annotations

HISTORY_CAP_DAYS: dict[str, int] = {"kraken": 720}  # API zwraca tylko ok. 720 ostatnich świec
UNVERIFIED_VOLUME_VENUES: frozenset[str] = frozenset({"foxbit"})  # jednostki wolumenu niepewne
