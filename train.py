
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "enhanced_box_office_data(2000-2024)u.csv"
MODEL_PATH = BASE_DIR / "model.joblib"
METADATA_PATH = BASE_DIR / "metadata.json"

TARGET = "$Worldwide"

FEATURES = [
    "Year",
    "Genres",
    "Rating",
    "Vote_Count",
    "Original_Language",
    "Production_Countries"
]

NUMERIC_FEATURES = [
    "Year",
    "Rating",
    "Vote_Count"
]

CATEGORICAL_FEATURES = [
    "Genres",
    "Original_Language",
    "Production_Countries"
]


def main():

    if not DATA_PATH.exists():
        raise FileNotFoundError("dataset.csv not found!")

    df = pd.read_csv(DATA_PATH)

    required_columns = FEATURES + [TARGET]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Convert rating into numeric format
    # Example: 6.126/10 becomes 6.126

    df["Rating"] = (
        df["Rating"]
        .astype("string")
        .str.extract(r"([-+]?\d*\.?\d+)")[0]
    )

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    df = df.dropna(subset=[TARGET]).copy()

    X = df[FEATURES].copy()
    y = df[TARGET].clip(lower=0)

    # Numerical preprocessing

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="median",
            add_indicator=True
        )),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="Unknown"
        )),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    # Combine preprocessing

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    # Extra Trees model

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", ExtraTreesRegressor(
            n_estimators=350,
            min_samples_leaf=2,
            max_features=0.9,
            random_state=42,
            n_jobs=-1
        ))
    ])

    # Split dataset

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    # Log transformation for revenue

    model = TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False
    )

    # Train model

    print("Training model...")

    model.fit(X_train, y_train)

    # Test model

    predictions = np.maximum(
        model.predict(X_test),
        0
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    # Save trained model

    joblib.dump(model, MODEL_PATH)

    # Create dropdown options

    options = {}

    for col in ["Year"] + CATEGORICAL_FEATURES:

        values = (
            df[col]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        options[col] = sorted(
            values,
            key=lambda value: (
                not value.isdigit(),
                int(value) if value.isdigit()
                else value.lower()
            )
        )

    # Save metadata

    metadata = {
        "target": TARGET,
        "features": FEATURES,
        "options": options,
        "metrics": {
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": float(r2)
        },
        "rows_used": int(len(df)),
        "dataset_year_min": int(df["Year"].min()),
        "dataset_year_max": int(df["Year"].max()),
        "note": (
            "Rating and Vote_Count are post-release signals. "
            "This is a retrospective revenue estimator, "
            "not a strict pre-release forecast."
        )
    }

    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    print("\nMODEL TRAINING COMPLETED!")
    print("-------------------------")
    print("Rows used:", len(df))
    print(f"MAE: ${mae:,.2f}")
    print(f"RMSE: ${rmse:,.2f}")
    print(f"R2 Score: {r2:.4f}")

    print("\nModel saved successfully!")
    print("model.joblib created")
    print("metadata.json created")


if __name__ == "__main__":
    main()
