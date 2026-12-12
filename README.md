# Network traffic prediction - Master Thesis

## Project Overview

Analiza szeregów czasowych i predykcja ruchu sieciowego na poziomie **instytucji**
(agregacja 1 h, pomocniczo 1 dzień).

## Dataset Description

**CESNET-TimeSeries24** - [zenodo.org/records/21945629](https://zenodo.org/records/21945629).
Archiwum `institutions.tar.gz` należy rozpakować do `dataset/`:

```
dataset/institutions/
├── identifiers.csv          # lista id instytucji
├── times/                   # times_10_minutes.csv, times_1_hour.csv, times_1_day.csv (UTC)
├── agg_10_minutes/<id>.csv
├── agg_1_hour/<id>.csv
└── agg_1_day/<id>.csv
```

Pliki CSV zawierają tylko przedziały z zarejestrowanym ruchem - loader nakłada je na pełną
siatkę czasu i oznacza braki (kolumna `gap`: `ok` / `outage` / `missing`).

## Download and run the project:
1. Clone the repository:
   ```
    git clone https://github.com/szybec31/Network_Traffic_Pred.git
    cd Network_Traffic_Pred
   ```
2. Create a virtual environment:
    ```
    python -m venv myvenv
    myvenv\Scripts\activate       # Windows
    source myvenv/bin/activate    # Linux/Mac
    ```
3. Install requirements:
   ```
   pip install -r requirements.txt
   ```
4. Run notebook (optional):
   ```
   python -m jupyterlab
   ```

## Important files and directories description:

```
notebooks/
├── 00_dataset_overview.ipynb   # opis kolumn, kompletność danych, ranking i wybór instytucji
├── 01_eda_institution.ipynb    # EDA jednej instytucji (parametry: INSTITUTION, AGG)
└── 02_eda_features.ipynb       # rozkłady i korelacje cech

src/
├── config.py     # ścieżki i stałe (niezależne od katalogu roboczego)
├── data.py       # load_institution, load_matrix, coverage, ...
├── features.py   # cechy kalendarzowe w czasie lokalnym, czeskie święta
├── eda.py        # podsumowania tabelaryczne
└── plots.py      # wykresy (set_style, plot_time_series, profile sezonowe, ...)
data/cache/       # cache generowany przez kod (ignorowany przez git)
reports/figures/  # wykresy do pracy (plots.save)
```

Użycie w notebooku:

```python
from src import data, plots
df = data.load_institution(0, agg="1h")   # indeks: time (UTC), + kolumna gap i cechy kalendarzowe
plots.set_style()
plots.plot_time_series(df, "n_bytes", unit="GB", rolling=["1D", "7D"])
```

## Author
- Szymon Bęczkowski
