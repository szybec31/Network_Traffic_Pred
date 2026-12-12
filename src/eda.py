"""Podsumowania tabelaryczne do EDA (nie modyfikują danych wejściowych)."""
from __future__ import annotations

import pandas as pd

from src.config import TARGET


def gap_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Liczba i odsetek przedziałów: ok / globalna przerwa / brak instytucji."""
    counts = df["gap"].value_counts().reindex(["ok", "outage", "missing"], fill_value=0)
    return pd.DataFrame({"liczba": counts, "odsetek_%": (100 * counts / len(df)).round(2)})


def outage_periods(coverage: pd.DataFrame) -> pd.DataFrame:
    """Ciągłe okresy globalnych przerw w zbieraniu danych (z ``data.coverage``)."""
    out = coverage[coverage["is_outage"]]
    if out.empty:
        return pd.DataFrame(columns=["start", "end", "periods"])
    step = coverage.index.to_series().diff().median()
    block = (out.index.to_series().diff() != step).cumsum()
    periods = out.index.to_series().groupby(block.to_numpy()).agg(["first", "last", "size"])
    periods.columns = ["start", "end", "periods"]
    return periods.reset_index(drop=True)


def basic_stats(df: pd.DataFrame, col: str = TARGET) -> pd.Series:
    """Statystyki opisowe + współczynnik zmienności (CV)."""
    s = df[col].dropna()
    stats = s.describe()
    stats["cv"] = s.std() / s.mean()
    stats["zeros"] = (s == 0).sum()
    return stats


# --- Stacjonarność ------------------------------------------------------------

# Warianty różnicowania dla każdej agregacji: nazwa -> opóźnienia (w przedziałach)
DIFFERENCING = {
    "10min": {"oryginał": (), "Δ1": (1,), "Δ144 (dobowa)": (144,), "Δ1008 (tygodniowa)": (1008,),
              "Δ1008 + Δ1": (1008, 1)},
    "1h": {"oryginał": (), "Δ1": (1,), "Δ24 (dobowa)": (24,), "Δ168 (tygodniowa)": (168,),
           "Δ168 + Δ1": (168, 1)},
    "1d": {"oryginał": (), "Δ1": (1,), "Δ7 (tygodniowa)": (7,), "Δ7 + Δ1": (7, 1)},
}
# Okno statystyk kroczących, liczba opóźnień ACF i opóźnienia sezonowe pokazywane w tabeli
STATIONARITY_PARAMS = {
    "10min": {"window": "7D", "nlags": 1008 + 36, "acf_lags": [1, 144, 1008]},
    "1h": {"window": "7D", "nlags": 24 * 8, "acf_lags": [1, 24, 168]},
    "1d": {"window": "30D", "nlags": 30, "acf_lags": [1, 7, 30]},
}


def acf(s: pd.Series, nlags: int) -> pd.Series:
    """Autokorelacja dla opóźnień 0..nlags (pary z brakami są pomijane)."""
    return pd.Series([s.autocorr(k) for k in range(nlags + 1)], index=range(nlags + 1), name="acf")


def stationarity_summary(s: pd.Series, variants: dict, window: str, acf_lags) -> pd.DataFrame:
    """Porównanie wariantów różnicowania pod kątem stacjonarności.

    * ``mean_*``/``std_*`` - średnia i odchylenie w 1. i 2. połowie okresu
      (dla szeregu stacjonarnego powinny być zbliżone),
    * ``rolling_mean_var`` - zmienność średniej kroczącej względem odchylenia szeregu
      (bliskie 0 = brak trendu / poziom stały),
    * ``acf_k`` - autokorelacja przy opóźnieniu k (wolno opadająca ACF = niestacjonarność).
    """
    from src.features import difference

    rows = {}
    for name, lags in variants.items():
        d = difference(s, lags).dropna()
        half = len(d) // 2
        first, second = d.iloc[:half], d.iloc[half:]
        rows[name] = {
            "mean_1": first.mean(), "mean_2": second.mean(),
            "std_1": first.std(), "std_2": second.std(),
            "rolling_mean_var": d.rolling(window).mean().std() / d.std(),
            **{f"acf_{k}": d.autocorr(k) for k in acf_lags},
        }
    return pd.DataFrame(rows).T


def _verdict(adf_p: float, kpss_p: float, alpha: float) -> str:
    adf_stationary, kpss_stationary = adf_p < alpha, kpss_p >= alpha
    if adf_stationary and kpss_stationary:
        return "stacjonarny"
    if not adf_stationary and not kpss_stationary:
        return "niestacjonarny (pierwiastek jednostkowy)"
    if adf_stationary:
        return "niejednoznaczny: brak pierw. jedn., ale zmienny poziom/wariancja"
    return "niejednoznaczny: zbyt mała moc testów"


def stationarity_tests(s: pd.Series, variants: dict, alpha: float = 0.05, maxlag: int | None = None) -> pd.DataFrame:
    """Testy ADF i KPSS dla każdego wariantu różnicowania.

    * ADF  - H0: pierwiastek jednostkowy (niestacjonarność); p < alpha => stacjonarny,
    * KPSS - H0: stacjonarność wokół stałej;                 p < alpha => niestacjonarny.

    Testy się uzupełniają, dlatego werdykt łączy oba. KPSS podaje p-value tylko
    w przedziale [0.01, 0.1] (wartości brzegowe oznaczają "<= 0.01" / ">= 0.1").
    Braki są usuwane przed testem, więc odcinki po obu stronach luki są sklejane.
    """
    import warnings

    from statsmodels.tools.sm_exceptions import InterpolationWarning
    from statsmodels.tsa.stattools import adfuller, kpss

    from src.features import difference

    rows = {}
    for name, lags in variants.items():
        d = difference(s, lags).dropna().to_numpy()
        adf_stat, adf_p, adf_lag, *_ = adfuller(d, maxlag=maxlag, autolag="AIC", result_object=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InterpolationWarning)
            kpss_stat, kpss_p, kpss_lag, _ = kpss(d, regression="c", nlags="auto", result_object=False)
        rows[name] = {
            "adf_stat": adf_stat, "adf_p": adf_p, "adf_lags": adf_lag,
            "kpss_stat": kpss_stat, "kpss_p": kpss_p, "kpss_lags": kpss_lag,
            "werdykt": _verdict(adf_p, kpss_p, alpha),
        }
    return pd.DataFrame(rows).T


def institutions_summary(matrix: pd.DataFrame, coverage: pd.DataFrame) -> pd.DataFrame:
    """Ranking instytucji na podstawie macierzy ``load_matrix`` (czas x instytucja).

    Odsetek braków liczony jest bez globalnych przerw - te są wspólne
    dla wszystkich instytucji i nie mówią nic o konkretnym szeregu.
    """
    valid = matrix.loc[~coverage["is_outage"].reindex(matrix.index, fill_value=False)]
    present = valid.notna()
    first = present.idxmax().where(present.any())
    last = present[::-1].idxmax().where(present.any())
    summary = pd.DataFrame({
        "mean": valid.mean(),
        "median": valid.median(),
        "cv": valid.std() / valid.mean(),
        "missing_%": 100 * (1 - present.mean()),
        "first": first,
        "last": last,
    })
    summary.index.name = "institution"
    return summary.sort_values("mean", ascending=False)
