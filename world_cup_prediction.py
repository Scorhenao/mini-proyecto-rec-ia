# world_cup_prediction.py
# ============================================================
# TALLER DE REFUERZO - MACHINE LEARNING
# Predicción del Equipo Ganador de la Copa Mundial de Fútbol
#
# REGIONAL ANTIOQUIA
# CENTRO DE SERVICIOS Y GESTIÓN EMPRESARIAL
# TECNOLOGÍA EN ANÁLISIS Y DESARROLLO DE SOFTWARE
#
# Autor del taller: Álvaro Pérez Niño - Instructor
# Desarrollo de solución: [Tu Nombre]
# ============================================================

import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

import seaborn as sns
import matplotlib.pyplot as plt


# ============================================================
# 1. CARGA DEL DATASET
# ============================================================

DATA_PATH = os.path.join("data", "world_cup_prediction_dataset.xlsx")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"No se encontró el archivo {DATA_PATH}. "
        f"Descárgalo desde GitHub y guárdalo en la carpeta 'data/'."
    )

df = pd.read_excel(DATA_PATH)

print("\n=== 1. VISTA INICIAL DEL DATASET ===\n")
print(df.head())
print("\nDimensiones del dataset:", df.shape)

print("\nInformación general del dataset:\n")
print(df.info())

print("\nEstadísticos descriptivos (numéricos):\n")
print(df.describe())


# ============================================================
# 2. COMPRENSIÓN DEL DATASET
#    (Variables clave para el modelo)
# ============================================================

# Asumimos que las columnas mínimas son (según enunciado):
# Year, Team, Champion, FIFA_Ranking, Avg_Player_Age,
# Team_Market_Value_Million, Wins_Last_10, Goals_Last_10,
# Goals_Conceded_Last_10, Players_in_Top5_Leagues,
# Coach_Experience_Years, WC_Experience_Players,
# Confederation_Strength_Index

print("\n=== 2. COLUMNAS DISPONIBLES ===\n")
print(df.columns.tolist())

# Solo a modo de ejemplo, verificamos si existen todas las esperadas
expected_cols = [
    "Year",
    "Team",
    "Champion",
    "FIFA_Ranking",
    "Avg_Player_Age",
    "Team_Market_Value_Million",
    "Wins_Last_10",
    "Goals_Last_10",
    "Goals_Conceded_Last_10",
    "Players_in_Top5_Leagues",
    "Coach_Experience_Years",
    "WC_Experience_Players",
    "Confederation_Strength_Index",
]

missing = [c for c in expected_cols if c not in df.columns]
if missing:
    print(
        "\n[ADVERTENCIA] Faltan columnas esperadas en el dataset:",
        missing,
        "\nRevisa el archivo, pueden haberse renombrado o cambiado.",
    )


# ============================================================
# 3. PREPARACIÓN Y LIMPIEZA DE DATOS
# ============================================================

print("\n=== 3. PREPARACIÓN Y LIMPIEZA DE DATOS ===\n")

# 3.1. Target y features
target_col = "Champion"

if target_col not in df.columns:
    raise ValueError(
        f"No se encontró la columna '{target_col}' en el dataset. "
        f"Verifica el archivo Excel."
    )

# Eliminamos filas donde Champion sea NaN (por seguridad)
df = df.dropna(subset=[target_col])

# Definimos X como el resto de columnas, pero
# REMOVEMOS identificadores directos que no queremos usar como features:
# Year y Team (pueden introducir sesgos históricos muy fuertes).
feature_cols = [
    "FIFA_Ranking",
    "Avg_Player_Age",
    "Team_Market_Value_Million",
    "Wins_Last_10",
    "Goals_Last_10",
    "Goals_Conceded_Last_10",
    "Players_in_Top5_Leagues",
    "Coach_Experience_Years",
    "WC_Experience_Players",
    "Confederation_Strength_Index",
]

# Filtramos solo las columnas que existan realmente
feature_cols = [c for c in feature_cols if c in df.columns]

X = df[feature_cols].copy()
y = df[target_col].astype(int)

print("Columnas usadas como features:\n", feature_cols)
print("\nDistribución de la variable objetivo (Champion):\n")
print(y.value_counts())


# 3.2. Manejo de valores faltantes
print("\nValores nulos por columna en features:\n")
print(X.isna().sum())

# Estrategia sencilla:
# - Para numéricos: rellenar con la mediana.
X = X.fillna(X.median(numeric_only=True))

# ============================================================
# 4. SEPARACIÓN TRAIN / TEST
# ============================================================

print("\n=== 4. TRAIN / TEST SPLIT ===\n")

# Usamos estratificación por Champion para mantener proporciones
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("Tamaño train:", X_train.shape, "Tamaño test:", X_test.shape)
print("Distribución y_train:\n", y_train.value_counts(normalize=True))
print("Distribución y_test:\n", y_test.value_counts(normalize=True))


# ============================================================
# 5. PIPELINE DE PREPROCESAMIENTO + MODELO
# ============================================================

print("\n=== 5. CONSTRUCCIÓN DEL PIPELINE (SCALER + LOGISTIC REGRESSION) ===\n")

numeric_features = feature_cols  # todas son numéricas en este ejemplo

# Transformador para numéricos: StandardScaler
numeric_transformer = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
    ]
)

# ColumnTransformer (por si en el futuro agregamos categóricas)
preprocess = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        # aquí se podrían agregar columnas categóricas con OneHotEncoder
    ]
)

# Modelo: Regresión Logística (binaria, interpretable)
log_reg = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",  # ayuda si hay desbalance (pocos campeones)
)

# Pipeline completo
clf = Pipeline(
    steps=[
        ("preprocess", preprocess),
        ("model", log_reg),
    ]
)

# ============================================================
# 6. ENTRENAMIENTO DEL MODELO
# ============================================================

print("\nEntrenando el modelo...\n")
clf.fit(X_train, y_train)

print("Modelo entrenado correctamente.")


# ============================================================
# 7. EVALUACIÓN DEL MODELO
# ============================================================

print("\n=== 7. EVALUACIÓN DEL MODELO EN TEST ===\n")

y_pred = clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1-score : {f1:.4f}\n")

print("Reporte de clasificación:\n")
print(classification_report(y_test, y_pred, zero_division=0))

cm = confusion_matrix(y_test, y_pred)
print("Matriz de confusión:\n", cm)

# Opcional: gráfico de matriz de confusión
plt.figure(figsize=(5, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Campeón", "Campeón"],
    yticklabels=["No Campeón", "Campeón"],
)
plt.title("Matriz de Confusión - Mundial (Champion vs No Champion)")
plt.xlabel("Predicción")
plt.ylabel("Real")
plt.tight_layout()
plt.show()


# ============================================================
# 8. GENERACIÓN DE PROBABILIDADES DE GANADOR
# ============================================================

print("\n=== 8. PROBABILIDADES DE SER CAMPEÓN POR EQUIPO ===\n")

# Obtenemos las probabilidades para TODO el dataset
probas = clf.predict_proba(X)[:, 1]  # probabilidad de Champion = 1

df_proba = df.copy()
df_proba["Champion_Proba"] = probas

# Tomamos el último año del dataset como referencia, por ejemplo 2022
last_year = int(df_proba["Year"].max())
df_last_world_cup = df_proba[df_proba["Year"] == last_year].copy()

# Ranking de equipos de ese año por probabilidad
df_last_world_cup = df_last_world_cup.sort_values(
    by="Champion_Proba", ascending=False
)

print(f"Ranking de probabilidades para el Mundial {last_year}:\n")
cols_to_show = ["Year", "Team", "Champion_Proba", "Champion"]
print(
    df_last_world_cup[cols_to_show]
    .head(10)
    .to_string(index=False, justify="left")
)


# ============================================================
# 9. INTERPRETACIÓN CRÍTICA DE RESULTADOS
# ============================================================

print("\n=== 9. INTERPRETACIÓN CRÍTICA (COMENTARIOS) ===\n")

print(
    """
1) Desbalance de clases:
   - Es probable que en el dataset haya muy pocos campeones (1 por año)
     frente a muchos no campeones.
   - Por eso se usó 'class_weight="balanced"' en la Regresión Logística.
   - Aun así, el modelo puede tender a predecir 'no campeón' con alta frecuencia.

2) Limitaciones del modelo:
   - Las variables son de tipo agregado (ranking FIFA, goles, victorias,
     experiencia, etc.), pero no incluyen todos los factores reales:
     lesiones, calendario, grupo, cruce en eliminatorias, clima, etc.
   - La variable 'Year' no se incluyó como feature para evitar que el
     modelo memorize campeones históricos por año.

3) Interpretación de las probabilidades:
   - La columna 'Champion_Proba' es una estimación de probabilidad relativa
     según el patrón histórico de las variables.
   - No debe interpretarse como un pronóstico absoluto, sino como
     'qué tan parecido es el perfil de este equipo a los campeones históricos'.

4) Posibles mejoras:
   - Probar modelos más complejos (RandomForest, XGBoost, Gradient Boosting)
     y comparar métricas con validación cruzada.
   - Agregar características (features) adicionales:
     diferencia de goles, racha sin derrotas, fuerza del grupo, etc.
   - Ajustar la selección de variables para reducir ruido
     y estudiar la importancia de cada feature.
"""
)

print("\n=== FIN DEL TALLER ===\n")
