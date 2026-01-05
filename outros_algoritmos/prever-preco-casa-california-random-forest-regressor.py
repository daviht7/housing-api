import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestRegressor

# =========================
# 1. Carregar o dataset
# =========================
df = pd.read_csv("data/housing.csv")

print("Shape do dataset:", df.shape)
print("\nPrimeiras linhas:")
print(df.head())

# =========================
# 2. Tratar valores ausentes
# =========================
df["total_bedrooms"] = df["total_bedrooms"].fillna(
    df["total_bedrooms"].mean()
)

# =========================
# 3. One-Hot Encoding
# =========================
df_encoded = pd.get_dummies(
    df,
    columns=["ocean_proximity"],
    drop_first=True
)

# =========================
# 4. Separar X e y
# =========================
y = df_encoded["median_house_value"]
X = df_encoded.drop(columns=["median_house_value"])

# =========================
# 5. Treino / Teste
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nDados de treino:", X_train.shape)
print("Dados de teste:", X_test.shape)

# =========================
# 6. Criar e treinar Random Forest
# =========================
rf = RandomForestRegressor(
    n_estimators=300,      # número de árvores
    max_depth=None,        # árvores crescem livremente
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1              # usa todos os núcleos
)

rf.fit(X_train, y_train)

# =========================
# 7. Avaliação
# =========================
y_pred = rf.predict(X_test)

print("\n📊 Avaliação do Random Forest:")
print("MAE :", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R²  :", r2_score(y_test, y_pred))

"""
Dados de treino: (16512, 12)
Dados de teste: (4128, 12)

📊 Avaliação do Random Forest:
MAE : 31497.26395994832
RMSE: 48755.708848209004
R²  : 0.818597156707337
"""

param_grid = {
    "n_estimators": [200, 300],
    "max_depth": [None, 20, 30],
    "min_samples_leaf": [1, 3, 5]
}

rf = RandomForestRegressor(
    random_state=42,
    n_jobs=-1
)

grid = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    scoring="r2",
    cv=3,
    n_jobs=-1,
    verbose=2
)

grid.fit(X_train, y_train)

print("🔧 Melhores hiperparâmetros:")
print(grid.best_params_)

print("\n📈 Melhor R² (CV):")
print(grid.best_score_)