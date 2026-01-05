# =========================
# 1. Imports
# =========================
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV

# =========================
# 2. Carregar o dataset
# =========================
df = pd.read_csv("data/housing.csv")

print("Shape do dataset:", df.shape)
print("\nPrimeiras linhas:")
print(df.head())

# =========================
# 3. Tratar valores ausentes
# =========================
df["total_bedrooms"] = df["total_bedrooms"].fillna(
    df["total_bedrooms"].mean()
)

# =========================
# 4. One-Hot Encoding
# =========================
df_encoded = pd.get_dummies(
    df,
    columns=["ocean_proximity"],
    drop_first=True
)

# =========================
# 5. Separar X e y
# =========================
y = df_encoded["median_house_value"]
X = df_encoded.drop(columns=["median_house_value"])

# =========================
# 6. Treino / Teste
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
# 7. Padronização (ESSENCIAL)
# =========================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# 8. Criar e treinar modelo KNN
# =========================
knn = KNeighborsRegressor(
    n_neighbors=15,
    weights="distance",   # melhora performance
    metric="minkowski"
)

knn.fit(X_train_scaled, y_train)

# =========================
# 9. Avaliação
# =========================
y_pred = knn.predict(X_test_scaled)

print("\n📊 Avaliação do KNN:")
print("MAE :", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R²  :", r2_score(y_test, y_pred))

"""

Dados de treino: (16512, 12)
Dados de teste: (4128, 12)
MAE : 40157.476342173046
RMSE: 60207.232038919494
R²  : 0.7233756140274319

"""

param_grid = {
    "n_neighbors": [3, 5, 7, 9, 15],
    "weights": ["uniform", "distance"]
}

grid = GridSearchCV(
    KNeighborsRegressor(),
    param_grid,
    scoring="r2",
    cv=5
)

grid.fit(X_train_scaled, y_train)

print("Melhor k:", grid.best_params_)