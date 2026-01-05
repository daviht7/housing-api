# =========================
# Imports
# =========================
import pandas as pd
import numpy as np
import pickle
from datetime import datetime
import os
import json
import platform
import sklearn
import xgboost

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


# =========================
# 1. Load data
# =========================
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print("Shape do dataset:", df.shape)
    return df


# =========================
# 2. Feature engineering
# =========================
def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Missing values
    df["total_bedrooms"] = df["total_bedrooms"].fillna(
        df["total_bedrooms"].mean()
    )

    # Engineered features
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    df["population_per_household"] = df["population"] / df["households"]
    df["rooms_per_person"] = df["total_rooms"] / df["population"]
    df["lat_long"] = df["latitude"] * df["longitude"]

    return df


# =========================
# 3. Prepare X and y
# =========================
def prepare_features(df: pd.DataFrame):
    df_encoded = pd.get_dummies(
        df,
        columns=["ocean_proximity"],
        drop_first=True
    )

    y = df_encoded["median_house_value"]
    X = df_encoded.drop(columns=["median_house_value"])

    return X, y


# =========================
# 4. Train model
# =========================
def train_model(X_train, y_train) -> XGBRegressor:
    model = XGBRegressor(
        n_estimators=700,
        learning_rate=0.03,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    return model


# =========================
# 5. Evaluate model
# =========================
def evaluate_model(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\n📊 Avaliação do modelo:")
    print("MAE :", mae)
    print("RMSE:", rmse)
    print("R²  :", r2)

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2)
    }



# =========================
# 6. Cross-validation
# =========================
def cross_validation(model, X, y, cv: int = 5) -> None:
    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="r2"
    )

    print("\n📈 Cross-validation R² por fold:")
    print(scores)
    print("R² médio:", scores.mean())


# =========================
# 7. Save artifacts
# =========================
def save_artifacts(
    model,
    feature_names,
    metrics: dict,
    model_dir: str = "model",
    base_name: str = "housing_xgb"
) -> None:
    """
    Salva modelo, features e metadados de forma versionada.
    """

    # garante diretório
    os.makedirs(model_dir, exist_ok=True)

    # timestamp para versionamento
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    model_path = os.path.join(
        model_dir, f"{base_name}_{timestamp}.pkl"
    )
    features_path = os.path.join(
        model_dir, f"{base_name}_{timestamp}_features.pkl"
    )
    metadata_path = os.path.join(
        model_dir, f"{base_name}_{timestamp}.json"
    )

    # salva modelo
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    # salva features
    with open(features_path, "wb") as f:
        pickle.dump(feature_names, f)

    # metadados
    metadata = {
        "model_name": base_name,
        "created_at": datetime.now().isoformat(),
        "metrics": metrics,
        "n_features": len(feature_names),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__
    }

    # salva metadados
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("\n💾 Artefatos salvos com sucesso!")
    print(f"📦 Modelo   : {model_path}")
    print(f"📑 Features : {features_path}")
    print(f"📊 Metadata : {metadata_path}")


# =========================
# 8. Main pipeline
# =========================
def main():

    # Load
    df = load_data("data/housing.csv")

    # Feature engineering
    df = feature_engineering(df)

    # Prepare X and y
    X, y = prepare_features(df)

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("\nDados de treino:", X_train.shape)
    print("Dados de teste:", X_test.shape)

    # Train
    model = train_model(X_train, y_train)

    # Evaluate
    metrics = evaluate_model(model, X_test, y_test)

    # Cross-validation (sanity check)
    cross_validation(model, X, y)

    # Save
    save_artifacts(
    model=model,
    feature_names=X_train.columns.tolist(),
    metrics=metrics
)


# =========================
# Entry point
# =========================
if __name__ == "__main__":
    main()


"""

Dados de treino: (16512, 12)
Dados de teste: (4128, 12)

📊 Avaliação do XGBoost:
MAE : 27860.294555664062
RMSE: 43280.59976394062
R²  : 0.8570514742320352
"""

"""
# =========================
# 7. GridSearch
# =========================
param_grid = {
    "n_estimators": [300, 500, 700],
    "learning_rate": [0.03, 0.05, 0.1],
    "max_depth": [4, 6, 8],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0]
}

grid = GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    scoring="r2",
    cv=3,
    n_jobs=-1,
    verbose=2
)

grid.fit(X_train, y_train)

# =========================
# 8. Resultados do Grid
# =========================
print("🔧 Melhores hiperparâmetros:")
print(grid.best_params_)

print("\n📈 Melhor R² (cross-validation):")
print(grid.best_score_)

"""

"""

importance = pd.Series(
    xgb.feature_importances_,
    index=X_train.columns
).sort_values(ascending=False)

print(importance.head(10))

"""