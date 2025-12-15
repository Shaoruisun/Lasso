import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def safe_mape(y_true, y_pred):
    with np.errstate(divide="ignore", invalid="ignore"):
        val = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return val if np.isfinite(val) else np.nan


def train_and_evaluate(all_X, y, cycles, split_ratio, group_name, out_dir):
    metrics_all = {}
    plt.figure(figsize=(8, 6), dpi=300)
    colors = plt.cm.viridis(np.linspace(0, 1, len(all_X)))

    for i, X in enumerate(all_X):
        split = int(len(X) * split_ratio)

        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        c_test = cycles[split:]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        model = GridSearchCV(
            Lasso(max_iter=5000),
            {"alpha": [0.2, 0.1, 0.01]},
            cv=5,
            n_jobs=-1
        ).fit(X_train, y_train)

        y_pred = model.predict(X_test)

        metrics_all[i] = {
            "R2": r2_score(y_test, y_pred),
            "MAE": mean_absolute_error(y_test, y_pred),
            "MSE": mean_squared_error(y_test, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
            "MAPE": safe_mape(y_test, y_pred),
            "y_pred": y_pred
        }

        plt.plot(c_test, y_pred, "--", lw=1.5, color=colors[i], label=f"G{i+1}")

    plt.plot(cycles, y, "k-", lw=2, label="True")
    plt.xlabel("Cycle Number")
    plt.ylabel("Capacity")
    plt.legend()
    plt.grid(False)
    plt.savefig(f"{out_dir}/cycles_{group_name}_split{split_ratio}.png", bbox_inches="tight")
    plt.close()

    return metrics_all
