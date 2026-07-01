import matplotlib.pyplot as plt
import seaborn as sns

# histogram rozkładu kolumny docelowej - przesłanych bajtów
def hist_chart(df,col='n_bytes'):
    #sns.histplot(x=np.log1p(df["n_bytes"]), bins=50)
    sns.histplot(x=df[col], bins=50)
    plt.title("Rozkład w przesłanych danych w gigabajtach") #log(n_bytes + 1)
    plt.xlabel(f"{col} [GB]")
    plt.grid()
    plt.show()

# wykres szeregu czasowego na całym okresie obejmowany przez plik
def full_time_series_plot(df):
    plt.figure(figsize=(15, 5))
    plt.plot(
        df["id_time"],
        df["n_bytes"],
        linewidth=0.7
    )
    plt.tight_layout()
    plt.grid(True)
    plt.xlabel("Time")
    plt.ylabel("Bytes [GB]")
    # plt.savefig("../charts/smote.png")
    plt.show()

# wykres średniej kroczącej
def step_mean_plot(df):
    window_day = 24
    window_week = 24 * 7

    df["rolling_day"] = (
        df["n_bytes"]
        .rolling(window_day)
        .mean()
    )

    df["rolling_week"] = (
        df["n_bytes"]
        .rolling(window_week)
        .mean()
    )

    plt.figure(figsize=(15,5))

    plt.plot(
        df["id_time"],
        df["n_bytes"],
        alpha=0.35,
        linewidth=0.5,
        label="Ruch"
    )

    plt.plot(
        df["id_time"],
        df["rolling_day"],
        linewidth=2,
        label="24 h"
    )

    plt.plot(
        df["id_time"],
        df["rolling_week"],
        linewidth=2,
        label="7 dni"
    )

    plt.legend()
    plt.grid(True)
    plt.title("Średnia krocząca")
    plt.show()

# Wykres szerego czasowego - wybrany okres od start do end
def time_series_plot(df, start, end, column='n_bytes'):
    subset = df[
        (df['id_time'] >= start) &
        (df['id_time'] < end)
        ]

    plt.figure(figsize=(15, 5))
    plt.plot(
        subset['id_time'],
        subset[column],
        linewidth=0.7
    )

    plt.title(f'{column}: {start}-{end}')
    plt.xlabel("Time")
    plt.ylabel("Bytes [GB]")
    plt.grid(True)
    plt.show()


def correlation_chart(df):
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap='coolwarm')
    plt.title('Macierz korelacji cech')
    # plt.savefig("../charts/Correlation_Matrix.png")
    plt.show()