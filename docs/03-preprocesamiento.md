# 03 — Preprocesamiento de Datos

Cubre 5 pasos de la rúbrica (total **6.5 pts**):
limpieza/imputación (1), outliers (2), codificación (1), escalamiento (1), selección (0.5).

> ⚠️ **Evitar data leakage:** haz el `train_test_split` **antes** de ajustar imputadores,
> escaladores, codificadores y balanceo. Ajusta (`fit`) solo con **train** y aplica
> (`transform`) a **test**. Lo ideal es encapsular todo en un `Pipeline` de scikit-learn.

---

## 5) Limpieza / Imputación de faltantes (1 pt)

### Diagnóstico
```python
df.isnull().sum()
df.isnull().mean().sort_values(ascending=False)   # % de faltantes
```

### Estrategias
| Situación | Acción |
|-----------|--------|
| Columna con >50–60% de faltantes | Considerar **eliminar la columna** |
| Faltantes pocos y aleatorios | **Imputar** |
| Filas duplicadas | `df.drop_duplicates()` |
| Valores imposibles (0 en glucosa, edad negativa) | Tratar como faltante y luego imputar |

### Imputación
```python
from sklearn.impute import SimpleImputer

# Numéricas: mediana (robusta a outliers) o media
num_imputer = SimpleImputer(strategy="median")

# Categóricas: moda / valor constante "Desconocido"
cat_imputer = SimpleImputer(strategy="most_frequent")
```
(Avanzado, suma valor: `KNNImputer` o `IterativeImputer`.)

**Documenta** qué imputaste y por qué (mediana vs media según asimetría).

---

## 6) Identificación y eliminación de outliers (2 pts)

### Detección — Rango Intercuartílico (IQR)
```python
def limites_iqr(serie, k=1.5):
    q1, q3 = serie.quantile(0.25), serie.quantile(0.75)
    iqr = q3 - q1
    return q1 - k*iqr, q3 + k*iqr

for col in num_cols:
    low, high = limites_iqr(df[col])
    n = ((df[col] < low) | (df[col] > high)).sum()
    print(f"{col}: {n} outliers")
```

### Detección — Z-score (para distribuciones ~normales)
```python
from scipy import stats
import numpy as np
z = np.abs(stats.zscore(df[num_cols]))
outliers = (z > 3).any(axis=1)
```

### Decisión (a criterio propio — justifícala)
- **Eliminar** si son claramente errores de captura o muy pocos.
- **Conservar/capar (winsorizing)** si son valores válidos pero extremos.
- **No tocar** si el modelo es robusto (árboles) y los outliers son informativos.

```python
# Ejemplo: eliminar filas fuera de límites IQR de columnas clave
mask = pd.Series(True, index=df.index)
for col in ["col1", "col2"]:
    low, high = limites_iqr(df[col])
    mask &= df[col].between(low, high)
df_clean = df[mask].copy()
print(f"Filas antes: {len(df)}, después: {len(df_clean)}")
```

**Documenta** cuántas filas eliminaste y el % del total (no elimines demasiado; >5–10% es sospechoso).

---

## 7) Codificación de variables categóricas (1 pt)

| Tipo | Técnica | Cuándo |
|------|---------|--------|
| Nominal (sin orden) | **One-Hot** (`pd.get_dummies` / `OneHotEncoder`) | Pocas categorías |
| Ordinal (con orden) | **Ordinal/Label** (`OrdinalEncoder`) | Bajo, Medio, Alto |
| Binaria | Mapeo 0/1 | Sí/No, M/F |
| Alta cardinalidad | Target/Frequency encoding | Muchas categorías |

```python
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

# One-Hot rápido con pandas
df_enc = pd.get_dummies(df, columns=cat_nominales, drop_first=True)

# Ordinal con orden explícito
orden = [["Bajo", "Medio", "Alto"]]
OrdinalEncoder(categories=orden).fit_transform(df[["nivel"]])
```

> Usa `drop_first=True` para evitar la trampa de la variable dummy (colinealidad).

---

## 8) Escalamiento de datos (1 pt)

Necesario para modelos sensibles a la escala: **KMeans, PCA, SVM, KNN, regresión logística**.
(Los árboles/boosting no lo requieren, pero no daña.)

| Scaler | Fórmula | Cuándo |
|--------|---------|--------|
| **StandardScaler** | (x−μ)/σ | Distribución ~normal; default para KMeans/PCA |
| **MinMaxScaler** | (x−min)/(max−min) | Rango [0,1], redes neuronales |
| **RobustScaler** | usa mediana e IQR | Cuando hay outliers residuales |

```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit SOLO en train
X_test_scaled  = scaler.transform(X_test)
```

---

## 9) Selección de variables (0.5 pts)

Objetivo: quedarte con las variables relevantes y quitar redundantes.

### Métodos
```python
# a) Eliminar por multicolinealidad (correlación alta)
corr = X.corr().abs()
# quita una de cada par con |r| > 0.85

# b) Baja varianza
from sklearn.feature_selection import VarianceThreshold
VarianceThreshold(threshold=0.0).fit(X)

# c) Univariante (supervisado)
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
SelectKBest(score_func=f_classif, k=10).fit(X, y)

# d) Importancia de árboles / RFE
from sklearn.ensemble import RandomForestClassifier
modelo = RandomForestClassifier(random_state=42).fit(X, y)
importancias = pd.Series(modelo.feature_importances_, index=X.columns).sort_values()
```

**Documenta** qué variables eliminaste y con qué criterio (ej. "quitamos `TotalCharges`
por r=0.85 con `tenure`").

---

## Recomendado: encapsular en Pipeline + ColumnTransformer

Evita leakage y hace el código limpio y reproducible:

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler())])
cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                     ("oh", OneHotEncoder(handle_unknown="ignore"))])

preprocesador = ColumnTransformer([("num", num_pipe, num_cols),
                                   ("cat", cat_pipe, cat_cols)])
```
