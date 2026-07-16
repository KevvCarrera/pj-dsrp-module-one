# 01 — Selección del Dataset (Originalidad, 2 pts)

La rúbrica premia la **originalidad**. Evita los datasets sobreexplotados
(**Titanic, Iris, Boston Housing, MNIST, Wine "clásico"**): suelen restar puntos de
originalidad. Abajo tienes opciones interesantes, con problema real y buen material para EDA.

## Criterios para un buen dataset

- ✅ Entre **500 y 50,000 filas** (suficiente para EDA y modelado, no tan grande que ralentice).
- ✅ Mezcla de variables **numéricas y categóricas** (permite lucir codificación y escalamiento).
- ✅ Algún **valor faltante** o **outliers** reales (justifica limpieza e imputación).
- ✅ Un problema **entendible y contable** (una buena historia para los "hallazgos").
- ✅ Licencia abierta y fuente citable (UCI, Kaggle, portales gov).

---

## Opción 2 — Predictivo (Clasificación)

Ideales si quieres el bonus de **balanceo + tuning** (clases desbalanceadas).

| Dataset | Problema | Por qué es bueno |
|---------|----------|------------------|
| **Telco Customer Churn** | ¿El cliente se va? (sí/no) | Mezcla num/categórica, desbalanceado, narrativa de negocio clara |
| **Online Shoppers Purchasing Intention** (UCI) | ¿La visita termina en compra? | Desbalanceado (~15% compra), ideal para SMOTE |
| **Bank Marketing** (UCI) | ¿Suscribe depósito a plazo? | Clásico de marketing, muy desbalanceado |
| **Heart Failure Clinical Records** (UCI) | ¿Fallecimiento durante seguimiento? | Salud, tamaño manejable (299 filas), interpretable |
| **Stroke Prediction** (Kaggle) | ¿Riesgo de ACV? | Faltantes reales en BMI, fuerte desbalance |

## Opción 2 — Predictivo (Regresión)

| Dataset | Problema | Por qué es bueno |
|---------|----------|------------------|
| **Wine Quality** (UCI, red+white) | Predecir calidad (score) | Muchas numéricas, correlaciones interesantes |
| **Bike Sharing Demand** (UCI) | Demanda de bicicletas por hora | Series/estacionalidad, features temporales |
| **Medical Cost / Insurance** (Kaggle) | Predecir costo del seguro | Mezcla num/categórica, relación clara con `smoker`/`bmi` |
| **Student Performance** (UCI) | Predecir nota final | Muchas categóricas, buen EDA social |

## Opción 1 — Clustering (Segmentación)

Ideales si quieres el bonus de **elbow + PCA**.

| Dataset | Problema | Por qué es bueno |
|---------|----------|------------------|
| **Mall Customer Segmentation** (Kaggle) | Segmentar clientes por gasto/ingreso | Clásico didáctico de clustering, visual |
| **Credit Card Customers** (Kaggle) | Segmentar usos de tarjeta | Muchas numéricas, requiere PCA para visualizar |
| **Country Data — "Help International"** (Kaggle) | Agrupar países por desarrollo | Narrativa socioeconómica potente |
| **Wholesale Customers** (UCI) | Segmentar clientes mayoristas | Pocas variables, muy limpio para KMeans |

---

## Cómo cargar el dataset en el notebook

### A) Desde un archivo local (recomendado para reproducibilidad)
Descarga el CSV, colócalo en una carpeta `data/` del repo y cárgalo:
```python
import pandas as pd
df = pd.read_csv("data/mi_dataset.csv")
df.shape
```

### B) Desde una URL directa
```python
url = "https://archive.ics.uci.edu/.../dataset.csv"
df = pd.read_csv(url)
```

### C) Desde datasets de librerías (menos "original", usar con criterio)
```python
from sklearn.datasets import fetch_openml
df = fetch_openml(name="...", as_frame=True).frame
```

## Documenta la fuente (importante para el punto de originalidad)

En la primera celda Markdown del notebook incluye:
- Nombre del dataset y **enlace a la fuente**.
- Descripción del **problema de negocio/científico**.
- **Diccionario de variables** (nombre, tipo, significado, unidad).
- Número de filas y columnas.

> **Tip:** una tabla de diccionario de datos bien hecha ya comunica seriedad y ayuda
> en todo el EDA posterior.
