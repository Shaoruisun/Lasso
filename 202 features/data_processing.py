import os
import numpy as np
import pandas as pd

CC_LEN = 1501
ICI_LEN = 101
INV_LEN = 1


def find_file_groups(folder_path):
    groups = {}
    for fname in os.listdir(folder_path):
        if not fname.endswith(".xlsx"):
            continue

        if "-CC-charge.xlsx" in fname:
            name, ftype = fname.replace("-CC-charge.xlsx", ""), "CC"
        elif "-ICI-charge.xlsx" in fname:
            name, ftype = fname.replace("-ICI-charge.xlsx", ""), "ICI"
        elif "-INV-charge.xlsx" in fname:
            name, ftype = fname.replace("-INV-charge.xlsx", ""), "INV"
        elif fname.endswith("-charge.xlsx"):
            name, ftype = fname.replace("-charge.xlsx", ""), "capacity"
        else:
            continue

        groups.setdefault(name, {})[ftype] = os.path.join(folder_path, fname)

    return {
        k: v for k, v in groups.items()
        if set(v.keys()) == {"CC", "ICI", "INV", "capacity"}
    }


def split_series(arr, step):
    return [arr[i:i + step] for i in range(0, len(arr), step)]


def sample_cc_curve(arr):
    if len(arr) < CC_LEN:
        return None

    idx_1 = np.linspace(0, 99, 50, dtype=int)
    idx_2 = np.linspace(100, 499, 35, dtype=int)
    idx_3 = np.linspace(500, 1500, 15, dtype=int)

    return np.concatenate([arr[idx_1], arr[idx_2], arr[idx_3]])


def process_data_multi(files):
    df_cc = pd.read_excel(files["CC"])
    df_ici = pd.read_excel(files["ICI"])
    df_inv = pd.read_excel(files["INV"])
    df_cap = pd.read_excel(files["capacity"]).drop(index=0)

    y = df_cap["Capacity"].dropna().values
    cycles = np.arange(1, len(y) + 1)

    all_X = []

    for g in range(9):
        cc_features, ici_features, inv_features = [], [], []

        for col in df_cc.columns:
            blocks = split_series(df_cc[col].dropna().values, CC_LEN)
            if len(blocks) <= g:
                break
            sampled = sample_cc_curve(blocks[g])
            if sampled is None:
                break
            cc_features.append(sampled)

        for col in df_ici.columns:
            blocks = split_series(df_ici[col].dropna().values, ICI_LEN)
            ici_features.append(blocks[g] if len(blocks) > g else np.array([np.nan]))

        for col in df_inv.columns:
            blocks = split_series(df_inv[col].dropna().values, INV_LEN)
            inv_features.append(blocks[g] if len(blocks) > g else np.array([np.nan]))


        X = np.column_stack((
            np.array(inv_features[1: ]).squeeze(),
            np.array(ici_features[1: ]).squeeze(),
            np.array(cc_features[1: ])
        ))

        all_X.append(X)

    return all_X, y, cycles
