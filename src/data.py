"""Wczytywanie danych CESNET-TimeSeries24 (poziom instytucji).

Pliki CSV zawierają tylko te przedziały czasu, w których zarejestrowano ruch,
więc ``load_institution`` nakłada je na pełną siatkę czasu z pliku ``times``.
Brakujące przedziały są oznaczane w kolumnie ``gap``:

* ``"ok"``      - rekord istnieje,
* ``"outage"``  - globalna przerwa w zbieraniu danych (brak u prawie wszystkich instytucji),
* ``"missing"`` - brak rekordu tylko dla tej instytucji.

Wartości w brakujących przedziałach zostają jako NaN - sposób uzupełniania
to decyzja modelowa, podejmowana świadomie na etapie przygotowania danych.
"""
from __future__ import annotations

import pandas as pd

from src.config import (
    AGGREGATIONS,
    CACHE_DIR,
    DATASET_DIR,
    OUTAGE_COVERAGE_THRESHOLD,
    TARGET,
)
from src.features import add_calendar_features


def _agg_info(agg: str) -> dict:
    if agg not in AGGREGATIONS:
        raise ValueError(f"Nieznana agregacja {agg!r}, dostępne: {list(AGGREGATIONS)}")
    return AGGREGATIONS[agg]


def list_institutions() -> list[int]:
    """Identyfikatory instytucji, dla których istnieją pliki z danymi."""
    ids = pd.read_csv(DATASET_DIR / "identifiers.csv")["id_institution"]
    return sorted(ids.astype(int).tolist())


def load_times(agg: str = "1h") -> pd.DataFrame:
    """Pełna siatka czasu: kolumny ``id_time`` i ``time`` (UTC)."""
    info = _agg_info(agg)
    times = pd.read_csv(DATASET_DIR / "times" / f"{info['times']}.csv")
    times["time"] = pd.to_datetime(times["time"], utc=True)
    return times


def load_raw(institution: int, agg: str = "1h", usecols: list[str] | None = None) -> pd.DataFrame:
    """Surowy plik CSV instytucji, bez żadnych modyfikacji."""
    info = _agg_info(agg)
    if usecols is not None and "id_time" not in usecols:
        usecols = ["id_time", *usecols]
    return pd.read_csv(DATASET_DIR / info["dir"] / f"{institution}.csv", usecols=usecols)


def coverage(agg: str = "1h", use_cache: bool = True) -> pd.DataFrame:
    """Dla każdego przedziału czasu: ile instytucji ma rekord i czy to globalna przerwa.

    Zwraca DataFrame indeksowany czasem z kolumnami ``n_institutions``,
    ``share`` i ``is_outage``. Wynik jest cache'owany w ``data/cache``.
    """
    cache_file = CACHE_DIR / f"coverage_{agg}.pkl"
    if use_cache and cache_file.exists():
        return pd.read_pickle(cache_file)

    times = load_times(agg)
    counts = pd.Series(0, index=times["id_time"])
    institutions = list_institutions()
    for inst in institutions:
        ids = load_raw(inst, agg, usecols=["id_time"])["id_time"]
        counts.loc[ids] += 1

    cov = pd.DataFrame({"n_institutions": counts.to_numpy()}, index=pd.DatetimeIndex(times["time"]))
    cov["share"] = cov["n_institutions"] / len(institutions)
    cov["is_outage"] = cov["share"] <= OUTAGE_COVERAGE_THRESHOLD

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cov.to_pickle(cache_file)
    return cov


def load_institution(
    institution: int,
    agg: str = "1h",
    calendar: bool = True,
    mark_gaps: bool = True,
) -> pd.DataFrame:
    """Szereg czasowy instytucji na pełnej siatce czasu, indeksowany ``time`` (UTC).

    Parameters
    ----------
    institution : identyfikator instytucji (nazwa pliku CSV)
    agg : "10min", "1h" lub "1d"
    calendar : dodaj cechy kalendarzowe (godzina, dzień tygodnia, święta, ...) w czasie lokalnym
    mark_gaps : dodaj kolumnę ``gap`` rozróżniającą globalne przerwy od braków instytucji
                (pierwsze wywołanie dla danej agregacji czyta wszystkie pliki i zapisuje cache)
    """
    times = load_times(agg)
    raw = load_raw(institution, agg)

    df = times.merge(raw, on="id_time", how="left").set_index("time")
    df.attrs.update(institution=institution, agg=agg)

    if mark_gaps:
        present = df[TARGET].notna()
        is_outage = coverage(agg)["is_outage"].reindex(df.index, fill_value=False)
        df["gap"] = "ok"
        df.loc[~present & is_outage, "gap"] = "outage"
        df.loc[~present & ~is_outage, "gap"] = "missing"
        df["gap"] = df["gap"].astype("category")

    if calendar:
        df = add_calendar_features(df, daily=(agg == "1d"))
    return df


def load_matrix(agg: str = "1h", column: str = TARGET, use_cache: bool = True) -> pd.DataFrame:
    """Jedna zmienna dla wszystkich instytucji: wiersze = czas (UTC), kolumny = id instytucji.

    Przydatne do porównań między instytucjami i wyboru szeregów do eksperymentów.
    Wynik jest cache'owany w ``data/cache``.
    """
    cache_file = CACHE_DIR / f"matrix_{agg}_{column}.pkl"
    if use_cache and cache_file.exists():
        return pd.read_pickle(cache_file)

    times = load_times(agg)
    series = {}
    for inst in list_institutions():
        raw = load_raw(inst, agg, usecols=[column]).set_index("id_time")[column]
        series[inst] = raw
    matrix = pd.DataFrame(series).reindex(times["id_time"])
    matrix.index = pd.DatetimeIndex(times["time"])
    matrix.columns.name = "institution"

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    matrix.to_pickle(cache_file)
    return matrix
