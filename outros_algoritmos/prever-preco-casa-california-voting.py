import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# =========================
# 1. Carregar dados
# =========================
df = pd.read_csv("data/housing.csv")

# =========================
# 2. Tratar NaN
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
    X, y, test_size=0.2, random_state=42
)

# =========================
# 6. Modelos base
# =========================
lr = LinearRegression()

rf = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

xgb = XGBRegressor(
    n_estimators=600,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

# =========================
# 7. Ensemble Voting
# =========================
voting = VotingRegressor(
    estimators=[
        ("lr", lr),
        ("rf", rf),
        ("xgb", xgb)
    ]
)

voting.fit(X_train, y_train)

# =========================
# 8. Avaliação
# =========================
y_pred = voting.predict(X_test)

print("\n📊 Avaliação do Voting Ensemble:")
print("MAE :", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R²  :", r2_score(y_test, y_pred))
