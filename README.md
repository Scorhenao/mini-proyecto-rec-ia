# Predicción del Equipo Ganador de la Copa Mundial de Fútbol usando Machine Learning

**REGIONAL ANTIOQUIA**  
**CENTRO DE SERVICIOS Y GESTIÓN EMPRESARIAL**  
**TECNOLOGÍA EN ANÁLISIS Y DESARROLLO DE SOFTWARE**  
**PYTHON (MACHINE LEARNING + BIG DATA)**  

**TALLER DE REFUERZO DE MACHINE LEARNING**  
**Documento elaborado por:** Álvaro Pérez Niño – Instructor  

---

## 1. Descripción del Taller

En este proyecto asumimos el rol de **analista de datos deportivos**.  
El objetivo es construir un **modelo de clasificación** que estime la probabilidad de que una selección nacional se convierta en campeona del Mundial de Fútbol, utilizando información histórica de los mundiales desde 1930 hasta 2022.

El dataset incluye tanto equipos campeones como no campeones, con variables como:

- `Year`: Año del Mundial  
- `Team`: Selección nacional  
- `Champion`: 1 = campeón oficial de ese año, 0 = no campeón  
- `FIFA_Ranking`: Ranking FIFA aproximado (sintético)  
- `Avg_Player_Age`: Edad promedio del plantel  
- `Team_Market_Value_Million`: Valor de mercado del plantel (en millones)  
- `Wins_Last_10`: Victorias en los últimos 10 partidos  
- `Goals_Last_10`: Goles anotados en los últimos 10 partidos  
- `Goals_Conceded_Last_10`: Goles recibidos en los últimos 10 partidos  
- `Players_in_Top5_Leagues`: Jugadores en ligas TOP 5 (experiencia en élite)  
- `Coach_Experience_Years`: Años de experiencia del director técnico  
- `WC_Experience_Players`: Jugadores con experiencia previa en mundiales  
- `Confederation_Strength_Index`: Índice sintético de fuerza de la confederación  

**URL del dataset (original):**  
https://github.com/aperezn298/CienciaDatosSENA/blob/main/04Datasets/world_cup_prediction_dataset.xlsx  

> Nota: para este proyecto, se descarga el Excel manualmente y se guarda localmente en la carpeta `data/`.

---

## 2. Estructura del Proyecto

```text
world_cup_ml/
├─ data/
│   └─ world_cup_prediction_dataset.xlsx   # Dataset descargado de GitHub
├─ world_cup_prediction.py                 # Script principal (pipeline de ML)
├─ requirements.txt                        # Dependencias del proyecto
└─ README.md                               # Este archivo
