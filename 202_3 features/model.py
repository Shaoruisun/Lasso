import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def train_and_evaluate(X, y, cycles, split_ratio, feature_type, group_name, out_dir):
    split = int(len(X) * split_ratio)

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = GridSearchCV(
        Lasso(max_iter=5000),
        {"alpha": [0.001]},
        cv=5,
        n_jobs=-1
    ).fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "R2": r2_score(y_test, y_pred),
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred))
    }

    pd.DataFrame(metrics, index=[0]).to_csv(
        f"{out_dir}/eval_{group_name}_{feature_type}_{split_ratio}.csv",
        index=False
    )

    return metrics
