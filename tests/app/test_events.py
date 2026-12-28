import pandas as pd

from fxstable.app.data import election_nights, events, upcoming


def test_calendar_lists_only_events_known_in_advance() -> None:
    table = events()
    assert not table.isna().any().any()
    assert not table.duplicated(["time_utc", "currency"]).any()
    assert (table["known_since"].dt.tz_localize("UTC") < table["time_utc"]).all()
    assert table["source"].str.startswith("https://").all()


def test_hours_match_the_local_time_of_each_event() -> None:
    table = events().assign(kind=lambda frame: frame["event"].str.split().str[0].str.strip(":"))
    places = {
        "Decyzja": ("America/New_York", 14, {2}),
        "Inflacja": ("America/Argentina/Buenos_Aires", 16, {0, 1, 2, 3, 4}),
        "Wybory": ("America/Argentina/Buenos_Aires", 18, {6}),
    }
    assert set(table["kind"]) == set(places)
    for kind, (zone, hour, days) in places.items():
        local = table.loc[table["kind"] == kind, "time_utc"].dt.tz_convert(zone)
        assert set(local.dt.hour) == {hour}
        assert set(local.dt.dayofweek) <= days


def test_upcoming_hides_dates_not_announced_yet() -> None:
    early = upcoming(events(), "ARS", pd.Timestamp("2026-10-01", tz="UTC"))
    assert not early["event"].str.startswith("Inflacja").any()


def test_upcoming_shows_two_nearest_dates_of_each_kind() -> None:
    now = pd.Timestamp("2026-12-29", tz="UTC")
    kinds = upcoming(events(), "ARS", now)["event"].str.split().str[0]
    assert kinds.value_counts().to_dict() == {"Inflacja": 2, "Decyzja": 2, "Wybory": 2}
    assert set(upcoming(events(), "NGN", now)["currency"]) == {"USD"}
    assert upcoming(events(), "ARS", pd.Timestamp("2030-01-01", tz="UTC")).empty


def test_election_is_joined_to_the_first_session_after_it() -> None:
    days = pd.to_datetime(["2025-10-24", "2025-10-27", "2025-10-28"])
    sessions = pd.DataFrame({"date": days, "night": [1.0, 2.0, 3.0], "target": [4.0, 5.0, 6.0]})
    joined = election_nights(events(), sessions)
    assert joined["date"].tolist() == [days[1]]
    assert joined["night"].tolist() == [2.0]
