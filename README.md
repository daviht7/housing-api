# 🏡 California Housing Price Prediction

Projeto de Machine Learning para previsão do preço médio de imóveis na Califórnia, utilizando dados do censo e modelos de regressão avançados.

---

## 📌 Objetivo

Construir um modelo capaz de prever o valor médio de imóveis por região, aplicando:
- Feature engineering
- Modelos de regressão não linear
- Validação estatística
- Deploy via API

---

## 📊 Dataset

- **Fonte:** California Housing Dataset
- **Registros:** 20.640
- **Features principais:**
  - Localização (latitude, longitude)
  - Renda média
  - Densidade populacional
  - Proximidade do oceano

O target (`median_house_value`) é limitado a USD 500.000.

---

## 🧠 Abordagem

### 🔹 Modelos testados
- Regressão Linear (baseline)
- KNN Regressor
- Random Forest Regressor
- **XGBoost Regressor (modelo final)**

### 🔹 Feature Engineering
Criação de variáveis derivadas para capturar densidade e qualidade habitacional:
- `rooms_per_household`
- `bedrooms_per_room`
- `population_per_household`
- `rooms_per_person`
- `lat_long`

---

## 🧪 Avaliação

### Hold-out (20%)
- **MAE:** ~27.8k USD
- **RMSE:** ~43.3k USD
- **R²:** **~0.857**

### Cross-validation (5-fold)
- R² médio ≈ 0.67  
- Variância explicada limitada pela granularidade dos dados (censo regional)

---

## 🧩 Pipeline

O projeto utiliza um `sklearn Pipeline` contendo:
1. Feature engineering customizado
2. One-Hot Encoding para variáveis categóricas
3. Modelo XGBoost

Isso garante consistência entre treino, validação e produção.

---

## 🚀 Deploy

O modelo foi disponibilizado via **FastAPI**, com:
- Endpoint `/predict`
- Logging profissional
- Validação de entrada
- Pipeline carregado via pickle

---

## 🛠️ Tecnologias

- Python
- Pandas / NumPy
- Scikit-learn
- XGBoost
- FastAPI

---

## 📂 Estrutura do Projeto

project/
│
├── data/
│ └── housing.csv
├── model/
│ └── housing_pipeline_xgb.pkl
├── train_pipeline.py
├── main.py (FastAPI)
├── requirements.txt
└── README.md


---

## 📈 Conclusão

O modelo atingiu desempenho próximo ao teto estatístico do dataset, com boa capacidade de generalização e pronto para uso em produção.

Projetos futuros podem incluir:
- Dados externos (crime, escolas)
- Análise geoespacial avançada
- Intervalos de confiança

---

## 👤 Autor

Projeto desenvolvido como estudo prático de Machine Learning aplicado a dados tabulares, com foco em boas práticas de engenharia e deploy.