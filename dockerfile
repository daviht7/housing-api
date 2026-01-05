# =========================
# Base image
# =========================
FROM python:3.11-slim

# =========================
# Variáveis de ambiente
# =========================
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# =========================
# Diretório de trabalho
# =========================
WORKDIR /app

# =========================
# Dependências do sistema
# =========================
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# =========================
# Copiar requirements
# =========================
COPY requirements.txt .

# =========================
# Instalar dependências Python
# =========================
RUN pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# =========================
# Copiar código da aplicação
# =========================
COPY . .

# =========================
# Expor porta da API
# =========================
EXPOSE 8000

# =========================
# Comando de inicialização
# =========================
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
