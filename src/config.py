"""Ścieżki i stałe projektu.

Ścieżki liczone są względem położenia tego pliku, więc działają niezależnie
od katalogu roboczego (notebook, skrypt, terminal).
"""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

# Surowe dane z Zenodo (CESNET-TimeSeries24, poziom: instytucje)
DATASET_DIR = ROOT_DIR / "dataset" / "institutions"

# Dane pośrednie generowane przez kod (można je w każdej chwili usunąć)
CACHE_DIR = ROOT_DIR / "data" / "cache"

# Wykresy do pracy / raportu
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

# Znaczniki czasu w zbiorze są w UTC; profile dobowe/tygodniowe liczymy w czasie lokalnym
LOCAL_TZ = "Europe/Prague"

# Dostępne agregacje: klucz -> (katalog z danymi, plik z czasami, częstotliwość pandas)
AGGREGATIONS = {
    "10min": {"dir": "agg_10_minutes", "times": "times_10_minutes", "freq": "10min"},
    "1h": {"dir": "agg_1_hour", "times": "times_1_hour", "freq": "h"},
    "1d": {"dir": "agg_1_day", "times": "times_1_day", "freq": "D"},
}

TARGET = "n_bytes"
VOLUME_COLS = ["n_flows", "n_packets", "n_bytes"]

# Znacznik czasu uznajemy za globalną przerwę w zbieraniu danych,
# jeśli rekord ma nie więcej niż taki odsetek instytucji
OUTAGE_COVERAGE_THRESHOLD = 0.05
