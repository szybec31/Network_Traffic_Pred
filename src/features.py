"""Cechy kalendarzowe (czas lokalny, weekendy, czeskie święta państwowe)."""
from __future__ import annotations

import datetime as dt

import pandas as pd

from src.config import LOCAL_TZ

WEEKDAY_LABELS = ["Pon", "Wt", "Śr", "Czw", "Pt", "Sob", "Nd"]


def _easter_sunday(year: int) -> dt.date:
    """Data Wielkanocy (algorytm Meeusa/Jonesa/Butchera, kalendarz gregoriański)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return dt.date(year, month, day + 1)


def czech_holidays(years) -> set[dt.date]:
    """Czeskie dni ustawowo wolne od pracy (CESNET to czeska sieć akademicka)."""
    fixed = [(1, 1), (5, 1), (5, 8), (7, 5), (7, 6), (9, 28), (10, 28), (11, 17), (12, 24), (12, 25), (12, 26)]
    result = set()
    for year in years:
        result.update(dt.date(year, m, d) for m, d in fixed)
        easter = _easter_sunday(year)
        result.add(easter - dt.timedelta(days=2))  # Wielki Piątek
        result.add(easter + dt.timedelta(days=1))  # Poniedziałek Wielkanocny
    return result


def difference(s: pd.Series, lags=()) -> pd.Series:
    """Różnicowanie kolejno po podanych opóźnieniach, np. ``(168, 1)`` = Δ168, potem Δ1.

    Opóźnienia są w liczbie przedziałów; szereg musi leżeć na pełnej siatce czasu
    (jak z ``load_institution``), wtedy przesunięcie o k przedziałów = k * krok czasu.
    Różnice sąsiadujące z brakami dają NaN - nie przeskakujemy przez luki.
    """
    for lag in lags:
        s = s - s.shift(lag)
    return s


def add_calendar_features(df: pd.DataFrame, tz: str = LOCAL_TZ, daily: bool = False) -> pd.DataFrame:
    """Dodaje cechy kalendarzowe liczone w czasie lokalnym.

    Indeks musi być ``DatetimeIndex`` ze strefą czasową (dane są w UTC).
    Dla agregacji dziennej (``daily=True``) data pochodzi bezpośrednio z
    indeksu - doba w zbiorze jest liczona w UTC, więc konwersja strefy
    niczego by nie poprawiła, a mogłaby przesunąć datę.
    """
    df = df.copy()
    local = df.index if daily else df.index.tz_convert(tz)

    if not daily:
        df["hour"] = local.hour
    df["weekday"] = local.dayofweek
    df["day"] = local.day
    df["month"] = local.month
    df["year"] = local.year
    df["week"] = local.isocalendar().week.to_numpy()

    holidays = czech_holidays(range(local.year.min(), local.year.max() + 1))
    dates = pd.Series(local.date, index=df.index)
    df["is_weekend"] = df["weekday"] >= 5
    df["is_holiday"] = dates.isin(holidays).to_numpy()
    df["is_workday"] = ~(df["is_weekend"] | df["is_holiday"])
    return df
