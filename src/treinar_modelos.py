"""
ENTREGA 2 — Treinamento e avaliação de modelos de ML
Algoritmos: Random Forest, SVM, MLP
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report

# ─────────────────────────────────────────────
# 1. CARREGAR O DATASET
# ─────────────────────────────────────────────

df = pd.read_csv("data/funcionarios_psicossocial.csv")

# ─────────────────────────────────────────────
# 2. PRÉ-PROCESSAMENTO
# Os modelos de ML só trabalham com números.
# Precisamos converter as colunas de texto.
# ─────────────────────────────────────────────

# Remover colunas que não ajudam na predição
df = df.drop(columns=["id", "nome"])

# Converter colunas categóricas (texto) em números
colunas_texto = ["genero", "escolaridade", "departamento", "cargo", "turno"]

le = LabelEncoder()
for coluna in colunas_texto:
    df[coluna] = le.fit_transform(df[coluna])

# ─────────────────────────────────────────────
# 3. SEPARAR FEATURES (X) E LABEL (y)
# X = tudo que o modelo usa para aprender
# y = o que o modelo precisa prever
# ─────────────────────────────────────────────

X = df.drop(columns=["risco_psicossocial"])
y = df["risco_psicossocial"]

# ─────────────────────────────────────────────
# 4. DIVIDIR EM TREINO (70%) E TESTE (30%)
# random_state=42 garante que a divisão seja
# sempre a mesma toda vez que rodar
# ─────────────────────────────────────────────

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y  # mantém a proporção de 0s e 1s nos dois conjuntos
)

print(f"Tamanho do treino: {len(X_treino)} funcionários")
print(f"Tamanho do teste:  {len(X_teste)} funcionários")

# ─────────────────────────────────────────────
# 5. NORMALIZAÇÃO
# SVM e MLP são sensíveis à escala dos dados.
# StandardScaler coloca tudo na mesma escala.
# Treinamos o scaler APENAS no treino para não
# "vazar" informações do teste pro modelo.
# ─────────────────────────────────────────────

scaler = StandardScaler()
X_treino_scaled = scaler.fit_transform(X_treino)
X_teste_scaled  = scaler.transform(X_teste)

# ─────────────────────────────────────────────
# 6. TREINAR E AVALIAR OS 3 MODELOS
# ─────────────────────────────────────────────

modelos = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,   # 100 árvores de decisão
        random_state=42
    ),
    "SVM": SVC(
        kernel="rbf",       # kernel radial — bom para dados não lineares
        random_state=42
    ),
    "MLP": MLPClassifier(
        hidden_layer_sizes=(64, 32),  # 2 camadas ocultas: 64 e 32 neurônios
        max_iter=500,                 # máximo de iterações para convergir
        random_state=42
    ),
}

for nome, modelo in modelos.items():
    print("\n" + "=" * 55)
    print(f"  {nome}")
    print("=" * 55)

    # Random Forest não precisa de normalização
    # SVM e MLP precisam — usamos os dados escalados
    if nome == "Random Forest":
        modelo.fit(X_treino, y_treino)
        y_pred = modelo.predict(X_teste)
    else:
        modelo.fit(X_treino_scaled, y_treino)
        y_pred = modelo.predict(X_teste_scaled)

    print(classification_report(
        y_teste, y_pred,
        target_names=["Baixo Risco", "Alto Risco"]
    ))