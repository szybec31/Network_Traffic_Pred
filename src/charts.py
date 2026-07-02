import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# histogram rozkładu kolumny docelowej - przesłanych bajtów
def plot_histogram(df,feature="n_bytes",bins=50,log_scale=False):

    plt.figure(figsize=(10,5))
    data = np.log1p(df[feature]) if log_scale else df[feature]
    sns.histplot(data=data,bins=bins)

    plt.title(f"Rozkład zmiennej {feature}")
    plt.xlabel(f"log({feature}+1)" if log_scale else feature)
    plt.ylabel("Liczba obserwacji")
    plt.grid(True)

    plt.tight_layout()
    plt.show()

# wykres szeregu czasowego na całym okresie obejmowany przez plik
def plot_time_series(df,feature="n_bytes"):
    plt.figure(figsize=(15,7))
    plt.plot(
        df["time"],
        df[feature],
        linewidth=0.9
    )
    plt.title(f"Szereg czasowy - {feature}")
    plt.xlabel("Czas")
    plt.ylabel(feature)

    plt.grid(True)
    plt.tight_layout()
    plt.show()

# wykres średniej kroczącej
def plot_rolling_mean(df,feature="n_bytes",day_window=24,week_window=168):

    rolling_day = (
        df[feature]
        .rolling(day_window)
        .mean()
    )

    rolling_week = (
        df[feature]
        .rolling(week_window)
        .mean()
    )

    plt.figure(figsize=(15,7))

    plt.plot(
        df["time"],
        df[feature],
        linewidth=0.5,
        alpha=0.35,
        label="Ruch"
    )

    plt.plot(
        df["time"],
        rolling_day,
        linewidth=2,
        label=f"24 h"
    )

    plt.plot(
        df["time"],
        rolling_week,
        linewidth=2,
        label=f"7 Dni"
    )

    plt.title(f"Średnia krocząca - {feature}")

    plt.xlabel("Czas")
    plt.ylabel(feature)

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.show()

# Wykres szeregu czasowego - wybrany miesiąc
def plot_month(df,year,month,feature="n_bytes"):

    subset = df[
        (df["time"].dt.year == year) &
        (df["time"].dt.month == month)
    ]

    plt.figure(figsize=(15,7))

    plt.plot(
        subset["time"],
        subset[feature],
        linewidth=0.8
    )

    plt.title(f"{month:02d}.{year}")
    plt.xlabel("Czas")
    plt.ylabel(f"{feature}) [GB]")
    plt.grid(True)

    plt.tight_layout()

    plt.show()

def plot_time_period(df,start,end,col="n_bytes"):

    subset = df[
        (df["time"] >= start) &
        (df["time"] <= end)
    ]

    plt.figure(figsize=(15,7))

    plt.plot(
        subset["time"],
        subset[col],
        linewidth=0.8
    )

    plt.title(f"{col}: {start} - {end}")
    plt.xlabel("Czas")
    plt.ylabel(col)

    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_correlation(df,feature=None):
    if feature is None:
        feature = [
            "n_bytes",
            "n_packets",
            "n_flows"
        ]

    plt.figure(figsize=(8,6))

    sns.heatmap(
        df[feature].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm"
    )

    plt.title("Macierz korelacji")

    plt.tight_layout()

    plt.show()

def print_basic_statistics(df,feature="n_bytes"):

    print("="*40)
    print(feature)
    print("="*40)

    print(df[feature].describe())

    print("\nWspółczynnik zmienności:")

    cv = df[feature].std()/df[feature].mean()

    print(f"{cv:.3f}")

def plot_hourly_profile(df, feature="n_bytes"):

    hourly = (
        df.groupby("hour")[feature]
        .mean()
        .sort_index()
    )

    plt.figure(figsize=(10,5))

    plt.plot(
        hourly.index,
        hourly.values,
        marker="o",
        linewidth=2
    )

    plt.xticks(range(24))

    plt.xlabel("Godzina")
    plt.ylabel(feature)
    plt.title(f"Średni profil dobowy ({feature})")

    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_weekday_profile(df, feature="n_bytes"):

    weekday = (
        df.groupby("weekday")[feature]
        .mean()
        .sort_index()
    )

    labels = [
        "Pon",
        "Wt",
        "Śr",
        "Czw",
        "Pt",
        "Sob",
        "Nd"
    ]

    plt.figure(figsize=(8,5))

    plt.bar(labels, weekday.values)

    plt.xlabel("Dzień tygodnia")
    plt.ylabel(feature)
    plt.title(f"Średni profil tygodniowy ({feature})")

    plt.grid(axis="y")

    plt.tight_layout()
    plt.show()

def plot_hourly_boxplot(df, feature="n_bytes"):

    plt.figure(figsize=(14,6))

    sns.boxplot(
        data=df,
        x="hour",
        y=feature
    )

    plt.xlabel("Godzina")
    plt.ylabel(feature)
    plt.title(f"Rozkład {feature} w poszczególnych godzinach")

    plt.grid(axis="y")

    plt.tight_layout()
    plt.show()

def plot_weekday_hour_heatmap(df, feature="n_bytes"):

    heatmap_data = (
        df
        .pivot_table(
            values=feature,
            index="weekday",
            columns="hour",
            aggfunc="mean"
        )
        .reindex([0,1,2,3,4,5,6])
    )

    heatmap_data.index = [
        "Pon",
        "Wt",
        "Śr",
        "Czw",
        "Pt",
        "Sob",
        "Nd"
    ]

    plt.figure(figsize=(14,5))

    sns.heatmap(
        heatmap_data,
        cmap="viridis",
        annot=False,
        linewidths=.5,
        cbar_kws={"label": feature}
    )

    plt.title(f"Średni {feature} według dnia tygodnia i godziny")

    plt.xlabel("Godzina")
    plt.ylabel("Dzień tygodnia")

    plt.tight_layout()

    plt.show()