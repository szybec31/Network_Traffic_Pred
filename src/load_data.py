import pandas as pd

# ładowanie wybranego pliku danych
# interval - agg_1_hour albo agg_10_minutes
# subnet - numer podsieci z przedziału 0 do 547

def load_data_csv(interval = "agg_1_hour", subnet = "0",time_file_name="times_1_hour"):
    times = pd.read_csv(f"../dataset/institution_subnets/times/{time_file_name}.csv")
    df = pd.read_csv(f"../dataset/institution_subnets/{interval}/{subnet}.csv")
    df = df.merge(times, on="id_time")

    df["time"] = pd.to_datetime(df["time"])

    df["hour"] = df["time"].dt.hour
    df["day"] = df["time"].dt.day
    df["month"] = df["time"].dt.month
    df["weekday"] = df["time"].dt.dayofweek
    df["week"] = df["time"].dt.isocalendar().week
    df["is_weekend"] = df["weekday"] >= 5
    return df