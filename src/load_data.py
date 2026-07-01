import pandas as pd

# ładowanie wybranego pliku danych
# interval - agg_1_hour albo agg_10_minutes
# subnet - numer podsieci z przedziału 0 do 547

def load_data_csv(interval = "agg_1_hour", subnet = "0"):
    df = pd.read_csv(f"../dataset/institution_subnets/{interval}/{subnet}.csv")
    return df