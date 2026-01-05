# =========================
# 1. Imports
# =========================
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# =========================
# 2. Carregar o dataset
# =========================
df = pd.read_csv("data/housing.csv")

print("Shape do dataset:", df.shape)
print("\nPrimeiras linhas:")
print(df.head())

df["total_bedrooms"] = df["total_bedrooms"].fillna(
    df["total_bedrooms"].mean()
)

# =========================
# 2.1. One-Hot Encoding
# =========================
df_encoded = pd.get_dummies(
    df,
    columns=["ocean_proximity"],
    drop_first=True  # evita multicolinearidade
)

# =========================
# 3. Separar features e target
# =========================
# Target: preço médio das casas
y = df_encoded["median_house_value"]
X = df_encoded.drop(columns=["median_house_value"])

# =========================
# 4. Divisão treino / teste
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
# 5. Criar e treinar o modelo
# =========================
model = LinearRegression()
model.fit(X_train, y_train)

# =========================
# 6. Avaliação
# =========================
y_pred = model.predict(X_test)

print("MAE :", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R²  :", r2_score(y_test, y_pred))

"""

Dados de treino: (16512, 12)
Dados de teste: (4128, 12)
MAE : 50701.77903133012
RMSE: 70031.41991955669
R²  : 0.6257351821159699

"""