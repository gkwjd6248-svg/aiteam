from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tracker import Tracker


DATA_PATH = Path(__file__).resolve().parent / "sample_dataset.csv"
RUNS_DIR = PROJECT_ROOT / "runs"
RANDOM_SEED = 42


def main() -> None:
    if not DATA_PATH.exists():
        from generate_sample_data import main as generate_sample_data

        generate_sample_data()

    tracker = Tracker("demo_training", runs_dir=RUNS_DIR)
    tracker.log_params(
        {
            "dataset": str(DATA_PATH),
            "target": "revenue_target",
            "random_seed": RANDOM_SEED,
            "fallback_sleep_seconds": 0.3,
        }
    )

    try:
        run_sklearn_training(tracker)
        tracker.finish("completed")
        print(f"Completed demo run: {tracker.run_dir}")
    except ImportError:
        run_fake_training(tracker)
        tracker.finish("completed")
        print(f"Completed fallback demo run: {tracker.run_dir}")
    except Exception:
        tracker.finish("failed")
        raise


def run_sklearn_training(tracker: Tracker) -> None:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df["day_of_year"] = df["date"].dt.dayofyear
    target = "revenue_target"
    features = [
        "region",
        "segment",
        "channel",
        "marketing_spend",
        "active_users",
        "support_tickets",
        "discount_rate",
        "day_of_year",
    ]

    x_train, x_valid, y_train, y_valid = train_test_split(
        df[features],
        df[target],
        test_size=0.25,
        random_state=RANDOM_SEED,
    )

    categorical_features = ["region", "segment", "channel"]
    numeric_features = ["marketing_spend", "active_users", "support_tickets", "discount_rate", "day_of_year"]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_features),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    x_train_prepared = preprocessor.fit_transform(x_train)
    x_valid_prepared = preprocessor.transform(x_valid)

    model = GradientBoostingRegressor(
        n_estimators=80,
        learning_rate=0.06,
        max_depth=3,
        random_state=RANDOM_SEED,
    )
    model.fit(x_train_prepared, y_train)

    for iteration, (train_pred, valid_pred) in enumerate(
        zip(model.staged_predict(x_train_prepared), model.staged_predict(x_valid_prepared)),
        start=1,
    ):
        train_rmse = rmse(y_train, train_pred, mean_squared_error)
        valid_rmse = rmse(y_valid, valid_pred, mean_squared_error)
        tracker.log(
            {
                "iteration": iteration,
                "train_rmse": float(train_rmse),
                "valid_rmse": float(valid_rmse),
                "train_mae": float(mean_absolute_error(y_train, train_pred)),
                "valid_mae": float(mean_absolute_error(y_valid, valid_pred)),
            }
        )
        time.sleep(0.05)

    feature_names = get_feature_names(preprocessor)
    importances = model.feature_importances_
    tracker.log_artifact(
        "feature_importance",
        [
            {"feature": str(feature), "importance": float(importance)}
            for feature, importance in zip(feature_names, importances)
        ],
    )

    final_pred = model.predict(x_valid_prepared)
    tracker.log_artifact(
        "predictions",
        {
            "y_true": [float(value) for value in y_valid.to_numpy()],
            "y_pred": [float(value) for value in final_pred],
        },
    )


def run_fake_training(tracker: Tracker) -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    feature_names = [
        "marketing_spend",
        "active_users",
        "support_tickets",
        "discount_rate",
        "segment_Enterprise",
        "region_North",
    ]

    train_loss = 680.0
    valid_loss = 760.0
    for iteration in range(1, 61):
        train_loss = train_loss * 0.955 + rng.normal(0, 4)
        valid_loss = valid_loss * 0.962 + rng.normal(0, 6)
        tracker.log(
            {
                "iteration": iteration,
                "train_rmse": float(max(train_loss, 95)),
                "valid_rmse": float(max(valid_loss, 120)),
                "train_mae": float(max(train_loss * 0.78, 70)),
                "valid_mae": float(max(valid_loss * 0.80, 95)),
            }
        )
        time.sleep(0.3)

    importances = rng.uniform(0.05, 1.0, size=len(feature_names))
    importances = importances / importances.sum()
    tracker.log_artifact(
        "feature_importance",
        [
            {"feature": feature, "importance": float(importance)}
            for feature, importance in zip(feature_names, importances)
        ],
    )

    y_true = rng.normal(3100, 520, size=160)
    y_pred = y_true + rng.normal(0, 170, size=160)
    tracker.log_artifact(
        "predictions",
        {
            "y_true": [float(value) for value in y_true],
            "y_pred": [float(value) for value in y_pred],
        },
    )


def get_feature_names(preprocessor: object) -> list[str]:
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        return [f"feature_{idx}" for idx in range(1, 1 + len(getattr(preprocessor, "transformers_", [])))]


def rmse(y_true: object, y_pred: object, mean_squared_error_func: object) -> float:
    try:
        return float(mean_squared_error_func(y_true, y_pred, squared=False))
    except TypeError:
        return float(np.sqrt(mean_squared_error_func(y_true, y_pred)))


if __name__ == "__main__":
    main()
