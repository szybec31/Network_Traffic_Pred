"""Wykresy EDA dla szeregów czasowych instytucji.

Funkcje przyjmują DataFrame z ``load_institution`` (indeks ``time``, cechy
kalendarzowe), zwracają ``Axes`` i przyjmują opcjonalny ``ax`` - dzięki temu
można je składać w siatki subplotów i zapisywać do ``reports/figures``.
Na początku notebooka wywołaj ``set_style()``.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from src.config import FIGURES_DIR
from src.features import WEEKDAY_LABELS

# Kolory kategoryczne - zawsze w tej kolejności (seria 1, 2, 3, ...)
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
OUTAGE_COLOR, MISSING_COLOR = "#ec4647", "#f2a600"

# Skala sekwencyjna (jeden odcień, jasny -> ciemny) i rozbieżna (dwa bieguny + szary środek)
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"]
)
DIVERGING_CMAP = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#84b9f3", "#efefef", "#f18a59", "#c0392b"])

UNITS = {"B": 1, "kB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12}


def set_style() -> None:
    """Spójny, stonowany styl wszystkich wykresów w projekcie."""
    plt.rcParams.update({
        "figure.figsize": (14, 5),
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": AXIS,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "legend.frameon": False,
        "lines.linewidth": 1.2,
        "axes.prop_cycle": plt.cycler(color=SERIES_COLORS),
    })
    pd.set_option("display.max_columns", None)


def to_unit(values, unit: str = "GB"):
    """Przelicza bajty na wybraną jednostkę (bez modyfikacji danych wejściowych)."""
    return values / UNITS[unit]


def _ax(ax, figsize=None):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def _label(col: str, unit: str | None) -> str:
    return f"{col} [{unit}]" if unit else col


def _series(df: pd.DataFrame, col: str, unit: str | None) -> pd.Series:
    s = df[col]
    return to_unit(s, unit) if unit else s


def save(fig_or_ax, name: str) -> None:
    """Zapis wykresu do reports/figures/<name>.png."""
    fig = fig_or_ax.figure if hasattr(fig_or_ax, "figure") else fig_or_ax
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=150, bbox_inches="tight")


# --- Szeregi czasowe ---------------------------------------------------------

def shade_gaps(ax, df: pd.DataFrame) -> None:
    """Zaznacza na osi czasu globalne przerwy (czerwone) i braki instytucji (żółte)."""
    if "gap" not in df:
        return
    step = df.index.to_series().diff().median()
    for kind, color, label in [("outage", OUTAGE_COLOR, "przerwa w zbieraniu"), ("missing", MISSING_COLOR, "brak danych")]:
        mask = (df["gap"] == kind).to_numpy()
        if not mask.any():
            continue
        # zamiana maski na ciągłe przedziały [start, koniec)
        edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
        for i, (a, b) in enumerate(zip(edges[::2], edges[1::2])):
            ax.axvspan(df.index[a], df.index[b - 1] + step, color=color, alpha=0.15, lw=0,
                       label=label if i == 0 else None)


def plot_time_series(df, col="n_bytes", unit="GB", start=None, end=None, rolling=None,
                     gaps=True, title=None, ax=None):
    """Szereg czasowy (opcjonalnie wycinek ``start``-``end`` i średnie kroczące).

    ``rolling`` - lista okien czasowych pandas, np. ``["1D", "7D"]``; okna czasowe
    działają tak samo dla każdej agregacji (10 min, 1 h, 1 dzień).
    """
    sub = df.loc[start:end]
    ax = _ax(ax)
    y = _series(sub, col, unit)
    ax.plot(sub.index, y, lw=0.8 if rolling else 1.0, alpha=0.4 if rolling else 1.0,
            color=SERIES_COLORS[0], label=col)
    for i, window in enumerate(rolling or [], start=1):
        ax.plot(sub.index, y.rolling(window, min_periods=1).mean(), lw=2,
                color=SERIES_COLORS[i], label=f"średnia krocząca {window}")
    if gaps:
        shade_gaps(ax, sub)
    ax.set(ylabel=_label(col, unit), title=title or f"{col}" + (f": {start} - {end}" if start or end else ""))
    if rolling or (gaps and "gap" in sub and (sub["gap"] != "ok").any()):
        ax.legend(loc="upper left")
    return ax


def plot_months(df, col="n_bytes", unit="GB", ncols=2):
    """Siatka małych wykresów: jeden miesiąc na panel, wspólna oś Y."""
    months = df.index.tz_localize(None).to_period("M").unique()
    nrows = int(np.ceil(len(months) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 2.6 * nrows), sharey=True, squeeze=False)
    y = _series(df, col, unit)
    for ax, month in zip(axes.flat, months):
        m = y[str(month)]
        ax.plot(m.index, m, lw=0.8, color=SERIES_COLORS[0])
        ax.set_title(str(month), fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
    for ax in axes.flat[len(months):]:
        ax.set_visible(False)
    fig.supylabel(_label(col, unit), color=TEXT_SECONDARY)
    fig.tight_layout()
    return fig


# --- Rozkłady ---------------------------------------------------------------

def plot_histogram(df, col="n_bytes", bins=50, log=False, ax=None):
    ax = _ax(ax, figsize=(10, 4))
    data = df[col].dropna()
    data = np.log1p(data) if log else data
    sns.histplot(x=data, bins=bins, ax=ax, color=SERIES_COLORS[0], edgecolor="white", linewidth=0.5)
    ax.set(title=f"Rozkład {col}", xlabel=f"log(1 + {col})" if log else col, ylabel="Liczba obserwacji")
    return ax


def plot_feature_histograms(df, cols, bins=50, log_cols=(), ncols=3):
    """Siatka histogramów wielu cech naraz."""
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 2.8 * nrows), squeeze=False)
    for ax, col in zip(axes.flat, cols):
        plot_histogram(df, col, bins=bins, log=col in log_cols, ax=ax)
        ax.set_title(col + (" (log)" if col in log_cols else ""), fontsize=10)
        ax.set(xlabel=None, ylabel=None)
    for ax in axes.flat[len(cols):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def plot_correlation(df, cols=None, method="pearson", ax=None):
    cols = cols or ["n_flows", "n_packets", "n_bytes"]
    size = max(6, 0.55 * len(cols))
    ax = _ax(ax, figsize=(size + 1, size))
    sns.heatmap(df[cols].corr(method=method), annot=len(cols) <= 12, fmt=".2f", cmap=DIVERGING_CMAP,
                vmin=-1, vmax=1, square=True, linewidths=1, linecolor="white", ax=ax,
                cbar_kws={"shrink": 0.7})
    ax.set_title(f"Macierz korelacji ({method})")
    ax.grid(False)
    return ax


# --- Sezonowość ---------------------------------------------------------------

def plot_hourly_profile(df, col="n_bytes", unit="GB", split_workdays=True, ax=None):
    """Średni profil dobowy (czas lokalny), osobno dni robocze i wolne."""
    ax = _ax(ax, figsize=(10, 4))
    y = _series(df, col, unit)
    groups = [("dni robocze", df["is_workday"]), ("weekendy i święta", ~df["is_workday"])] \
        if split_workdays else [("wszystkie dni", pd.Series(True, index=df.index))]
    for i, (label, mask) in enumerate(groups):
        prof = y[mask].groupby(df.loc[mask, "hour"]).mean()
        ax.plot(prof.index, prof.values, marker="o", ms=4, lw=2, color=SERIES_COLORS[i], label=label)
    ax.set(xticks=range(24), xlabel="Godzina (czas lokalny)", ylabel=_label(col, unit),
           title=f"Średni profil dobowy - {col}")
    if split_workdays:
        ax.legend()
    return ax


def plot_weekday_profile(df, col="n_bytes", unit="GB", ax=None):
    ax = _ax(ax, figsize=(8, 4))
    prof = _series(df, col, unit).groupby(df["weekday"]).mean().reindex(range(7))
    ax.bar(WEEKDAY_LABELS, prof.values, color=SERIES_COLORS[0], width=0.7)
    ax.set(ylabel=_label(col, unit), title=f"Średni profil tygodniowy - {col}")
    ax.grid(axis="x", visible=False)
    return ax


def plot_hourly_boxplot(df, col="n_bytes", unit="GB", ax=None):
    ax = _ax(ax)
    data = pd.DataFrame({"hour": df["hour"], "y": _series(df, col, unit)}).dropna()
    sns.boxplot(data=data, x="hour", y="y", ax=ax, color="#84b9f3", fliersize=1.5, linewidth=0.8)
    ax.set(xlabel="Godzina (czas lokalny)", ylabel=_label(col, unit), title=f"Rozkład {col} w kolejnych godzinach")
    return ax


def plot_weekday_hour_heatmap(df, col="n_bytes", unit="GB", ax=None):
    ax = _ax(ax, figsize=(14, 4))
    table = (pd.DataFrame({"weekday": df["weekday"], "hour": df["hour"], "y": _series(df, col, unit)})
             .pivot_table(values="y", index="weekday", columns="hour", aggfunc="mean")
             .reindex(range(7)))
    table.index = WEEKDAY_LABELS
    sns.heatmap(table, cmap=SEQUENTIAL_CMAP, linewidths=0.5, linecolor="white", ax=ax,
                cbar_kws={"label": _label(col, unit)})
    ax.set(xlabel="Godzina (czas lokalny)", ylabel=None, title=f"Średni {col} wg dnia tygodnia i godziny")
    ax.grid(False)
    return ax


# --- Stacjonarność ------------------------------------------------------------

def plot_acf(s: pd.Series, nlags: int, seasonal_lags=(), ax=None):
    """Wykres autokorelacji z przybliżonym 95% przedziałem dla białego szumu (±1.96/√n)."""
    from src.eda import acf

    ax = _ax(ax, figsize=(6, 3))
    r = acf(s, nlags).iloc[1:]
    ax.vlines(r.index, 0, r.values, color=SERIES_COLORS[0], lw=1)
    bound = 1.96 / np.sqrt(s.notna().sum())
    ax.axhspan(-bound, bound, color=SERIES_COLORS[0], alpha=0.12, lw=0)
    ax.axhline(0, color=AXIS, lw=0.8)
    for lag in seasonal_lags:
        if lag <= nlags:
            ax.axvline(lag, color=TEXT_SECONDARY, lw=0.8, ls=":")
    ax.set(ylim=(-1.05, 1.05), xlim=(0, nlags + 1), xlabel="opóźnienie", title="ACF")
    return ax


def plot_differencing(df, col="n_bytes", unit="GB", agg="1h", variants=None, log=False):
    """Różnicowanie szeregu: dla każdego wariantu szereg + średnia/odchylenie kroczące oraz ACF.

    Szereg stacjonarny ma stałą średnią i wariancję w czasie (płaskie linie kroczące)
    i szybko wygasającą ACF. ``log=True`` różnicuje log(1 + x), co stabilizuje wariancję
    (wtedy ``unit`` jest ignorowany).
    """
    from src.eda import DIFFERENCING, STATIONARITY_PARAMS
    from src.features import difference

    params = STATIONARITY_PARAMS[agg]
    variants = variants or DIFFERENCING[agg]
    base = np.log1p(df[col]) if log else _series(df, col, unit)
    ylabel = f"log(1 + {col})" if log else _label(col, unit)
    seasonal = [k for k in params["acf_lags"] if k > 1]

    fig, axes = plt.subplots(len(variants), 2, figsize=(15, 2.8 * len(variants)), squeeze=False,
                             gridspec_kw={"width_ratios": [3, 1]})
    for i, ((name, lags), (ax_ts, ax_acf)) in enumerate(zip(variants.items(), axes)):
        d = difference(base, lags)
        ax_ts.plot(d.index, d, lw=0.5, color="#84b9f3", label="szereg")
        ax_ts.plot(d.index, d.rolling(params["window"], min_periods=1).mean(), lw=1.8,
                   color=SERIES_COLORS[1], label=f"średnia krocząca {params['window']}")
        ax_ts.plot(d.index, d.rolling(params["window"], min_periods=2).std(), lw=1.8,
                   color=SERIES_COLORS[2], label=f"odchylenie kroczące {params['window']}")
        ax_ts.set_title(name, fontsize=11)
        ax_ts.set_ylabel(ylabel if i == 0 else None)
        plot_acf(d, params["nlags"], seasonal, ax=ax_acf)
        ax_acf.set_title(f"ACF - {name}", fontsize=11)
        if i < len(variants) - 1:
            ax_acf.set_xlabel(None)
    axes[0, 0].legend(loc="upper left", ncols=3)
    fig.tight_layout()
    return fig
