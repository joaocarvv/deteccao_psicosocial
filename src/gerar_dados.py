"""
Geração de dados mockados para detecção de problemas psicossociais no trabalho.

Baseado no modelo de Karasek (Demanda-Controle) e nas dimensões do COPSOQ,
os dados simulam funcionários com diferentes perfis de risco psicossocial.

Variáveis geradas:
  - Demográficas: idade, genero, escolaridade
  - Ocupacionais: cargo, departamento, turno, tempo_empresa
  - Fatores de risco: horas_extras, carga_trabalho, autonomia, suporte_chefia,
                      relacionamento_colegas, clareza_funcao, reconhecimento
  - Saúde/comportamento: absenteismo, produtividade, satisfacao
  - Alvo (label): risco_psicossocial (0 = baixo, 1 = alto)
"""

import numpy as np
import pandas as pd
from faker import Faker

# ─────────────────────────────────────────────
# CONFIGURAÇÕES GERAIS
# ─────────────────────────────────────────────
SEED = 42
N = 500  # número de funcionários

np.random.seed(SEED)
fake = Faker("pt_BR")
Faker.seed(SEED)

# ─────────────────────────────────────────────
# 1. FEATURES INDEPENDENTES
# Dados que existem por si só, sem depender de outros campos.
# ─────────────────────────────────────────────

# Identificação fictícia
ids = [f"FUNC-{str(i).zfill(4)}" for i in range(1, N + 1)]
nomes = [fake.name() for _ in range(N)]

# Dados demográficos
idades = np.random.randint(20, 61, size=N)  # 20 a 60 anos

generos = np.random.choice(
    ["Masculino", "Feminino", "Outro"],
    size=N,
    p=[0.48, 0.48, 0.04],
)

escolaridades = np.random.choice(
    ["Ensino Médio", "Técnico", "Superior", "Pós-graduação"],
    size=N,
    p=[0.20, 0.20, 0.40, 0.20],
)

# Dados ocupacionais
departamentos = np.random.choice(
    ["TI", "Financeiro", "RH", "Operações", "Comercial", "Jurídico"],
    size=N,
    p=[0.20, 0.15, 0.10, 0.25, 0.20, 0.10],
)

cargos = np.random.choice(
    ["Analista", "Assistente", "Coordenador", "Gerente", "Técnico", "Estagiário"],
    size=N,
    p=[0.30, 0.20, 0.15, 0.10, 0.15, 0.10],
)

turnos = np.random.choice(
    ["Manhã", "Tarde", "Noturno", "Integral"],
    size=N,
    p=[0.30, 0.25, 0.15, 0.30],
)

tempo_empresa = np.random.exponential(scale=4, size=N).clip(0.5, 30).round(1)
# exponential: maioria tem pouco tempo, alguns são veteranos (distribuição realista)

# ─────────────────────────────────────────────
# 2. FEATURES COM CORRELAÇÃO (escala 1-10)
# Geradas com ruído, mas influenciadas por fatores anteriores.
# Escala: 1 = muito ruim, 10 = muito bom
# ─────────────────────────────────────────────

def ruido(n, std=1.0):
    """Adiciona ruído gaussiano para simular imperfeição dos dados reais."""
    return np.random.normal(0, std, size=n)

# Horas extras semanais (0 a 20h)
# Turnos noturnos e operações tendem a ter mais horas extras
horas_extras_base = np.where(turnos == "Noturno", 8, 4)
horas_extras_base = np.where(departamentos == "Operações", horas_extras_base + 3, horas_extras_base)
horas_extras = (horas_extras_base + np.random.exponential(2, N)).clip(0, 20).round(1)

# Carga de trabalho percebida (1-10) — maior carga = mais risco
# Influenciada por horas extras e cargo de gestão
carga_trabalho = (
    5
    + (horas_extras / 20) * 3       # mais horas → mais carga percebida
    + np.where(cargos == "Gerente", 1.5, 0)
    + ruido(N)
).clip(1, 10).round(1)

# Autonomia (1-10) — maior autonomia = menos risco
# Cargos mais altos tendem a ter mais autonomia
autonomia_base = np.where(cargos == "Gerente", 7, np.where(cargos == "Coordenador", 6, 4))
autonomia = (autonomia_base + ruido(N, 1.5)).clip(1, 10).round(1)

# Suporte da chefia (1-10) — maior suporte = menos risco
suporte_chefia = (5 + ruido(N, 2)).clip(1, 10).round(1)

# Relacionamento com colegas (1-10) — melhor relação = menos risco
relacionamento_colegas = (6 + ruido(N, 1.5)).clip(1, 10).round(1)

# Clareza de função (1-10) — sabe o que deve fazer? — mais clareza = menos risco
# Estagiários e novatos tendem a ter menos clareza
clareza_funcao_base = np.where(cargos == "Estagiário", 4, 6)
clareza_funcao_base = np.where(tempo_empresa < 1, clareza_funcao_base - 1, clareza_funcao_base)
clareza_funcao = (clareza_funcao_base + ruido(N, 1.5)).clip(1, 10).round(1)

# Reconhecimento (1-10) — sente que seu trabalho é valorizado?
reconhecimento = (5 + ruido(N, 2)).clip(1, 10).round(1)

# ─────────────────────────────────────────────
# 3. VARIÁVEIS DE SAÚDE E COMPORTAMENTO
# Dependem das features de risco acima.
# ─────────────────────────────────────────────

# Satisfação geral (1-10) — influenciada positivamente por suporte, reconhecimento e autonomia
satisfacao = (
    0.3 * suporte_chefia
    + 0.3 * reconhecimento
    + 0.2 * autonomia
    + 0.2 * relacionamento_colegas
    + ruido(N)
).clip(1, 10).round(1)

# Produtividade auto-declarada (1-10) — alta carga pode aumentar ou diminuir
produtividade = (
    satisfacao * 0.5
    - (carga_trabalho - 5) * 0.3   # carga muito alta reduz produtividade
    + ruido(N)
).clip(1, 10).round(1)

# Absenteísmo: dias faltados nos últimos 12 meses
# Maior risco → mais faltas
absenteismo_base = (
    (carga_trabalho / 10) * 5
    + ((10 - satisfacao) / 10) * 5
    + np.random.exponential(1, N)
).clip(0, 30).round(0).astype(int)

# ─────────────────────────────────────────────
# 4. CÁLCULO DO SCORE DE RISCO E LABEL
# Combinação ponderada dos fatores de risco.
# Fatores negativos aumentam o risco; positivos reduzem.
# ─────────────────────────────────────────────

score_risco = (
    + 0.25 * carga_trabalho          # alta carga → maior risco
    - 0.20 * autonomia               # mais autonomia → menor risco
    - 0.20 * suporte_chefia          # mais suporte → menor risco
    - 0.10 * relacionamento_colegas  # melhor relacionamento → menor risco
    - 0.10 * clareza_funcao          # mais clareza → menor risco
    - 0.10 * reconhecimento          # mais reconhecimento → menor risco
    + 0.05 * (horas_extras / 2)      # horas extras elevadas → maior risco
    + ruido(N, 0.5)                  # ruído final para imperfeição realista
)

# Normaliza o score para 0-1 e aplica threshold de 50% para definir risco
score_normalizado = (score_risco - score_risco.min()) / (score_risco.max() - score_risco.min())
risco_psicossocial = (score_normalizado >= 0.5).astype(int)

# ─────────────────────────────────────────────
# 5. MONTAGEM DO DATAFRAME E EXPORTAÇÃO
# ─────────────────────────────────────────────

df = pd.DataFrame({
    # Identificação
    "id": ids,
    "nome": nomes,

    # Demográficas
    "idade": idades,
    "genero": generos,
    "escolaridade": escolaridades,

    # Ocupacionais
    "departamento": departamentos,
    "cargo": cargos,
    "turno": turnos,
    "tempo_empresa_anos": tempo_empresa,

    # Fatores psicossociais (escala 1-10)
    "horas_extras_semana": horas_extras,
    "carga_trabalho": carga_trabalho,
    "autonomia": autonomia,
    "suporte_chefia": suporte_chefia,
    "relacionamento_colegas": relacionamento_colegas,
    "clareza_funcao": clareza_funcao,
    "reconhecimento": reconhecimento,

    # Saúde e comportamento
    "satisfacao": satisfacao,
    "produtividade": produtividade,
    "absenteismo_dias": absenteismo_base,

    # Label alvo
    "risco_psicossocial": risco_psicossocial,
})

df.to_csv("data/funcionarios_psicossocial.csv", index=False)

# ─────────────────────────────────────────────
# 6. RELATÓRIO RÁPIDO NO TERMINAL
# ─────────────────────────────────────────────

print("=" * 55)
print("  DATASET GERADO — PROBLEMAS PSICOSSOCIAIS")
print("=" * 55)
print(f"\nTotal de funcionários: {len(df)}")
print(f"Total de colunas:      {len(df.columns)}")
print(f"\nDistribuição do risco psicossocial:")
contagem = df["risco_psicossocial"].value_counts()
print(f"  Baixo risco (0): {contagem[0]} ({contagem[0]/N*100:.1f}%)")
print(f"  Alto risco  (1): {contagem[1]} ({contagem[1]/N*100:.1f}%)")

print(f"\nMédias dos fatores psicossociais:")
fatores = ["carga_trabalho", "autonomia", "suporte_chefia",
           "relacionamento_colegas", "clareza_funcao", "reconhecimento",
           "satisfacao", "produtividade"]
for f in fatores:
    media_baixo = df[df["risco_psicossocial"] == 0][f].mean()
    media_alto  = df[df["risco_psicossocial"] == 1][f].mean()
    print(f"  {f:<30} | Baixo risco: {media_baixo:.2f} | Alto risco: {media_alto:.2f}")

print(f"\nAbsenteísmo médio:")
print(f"  Baixo risco: {df[df['risco_psicossocial']==0]['absenteismo_dias'].mean():.1f} dias")
print(f"  Alto risco:  {df[df['risco_psicossocial']==1]['absenteismo_dias'].mean():.1f} dias")

print(f"\nPrimeiras linhas do dataset:")
print(df.head(10).to_string(index=False))
print("\nArquivo salvo: funcionarios_psicossocial.csv")