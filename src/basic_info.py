import pandas as pd
import numpy as np

def basic_info(df, dest_col='n_bytes',B=1):
    # df = df.drop(['Id'],axis=1)
    df[dest_col] = df[dest_col] / 10**B  # Konwersja na wybrany rząd (GB,MB,kB,B)
    y = df[dest_col]
    X = df.drop([dest_col], axis=1)
    categorial_features = X.select_dtypes(include=['category', 'str', 'object', 'bool', 'datetime64[us, UTC]']).columns.tolist()
    numerical_features = X.select_dtypes(include=['int64', 'float64', 'int32', 'UInt32']).columns.tolist()

    n_samples = len(X)
    n_features = len(X.T)
    #classes, counts = np.unique(y, return_counts=True)
    #imbalanced_ratio = np.max(counts) / np.min(counts)

    print("n_samples: ", n_samples)
    print("n_features: ", n_features)
    print("categorical: ", len(categorial_features))
    print("numerical: ", len(numerical_features))
    return df