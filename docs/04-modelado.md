# 04 — Modelado y Evaluación (2.5 pts) + Bonus (+2 pts)

Desarrolla **solo una** de las dos opciones en tu notebook.

---

# OPCIÓN 1 — Clusterización (KMeans)

Problema no supervisado: descubrir grupos naturales. **No hay `target`.**

## Entrenamiento base
```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

X_scaled = scaler.fit_transform(X)          # ¡escalar es obligatorio!
km = KMeans(n_clusters=4, random_state=42, n_init=10)
labels = km.fit_predict(X_scaled)

sil = silhouette_score(X_scaled, labels)
print(f"Coeficiente de silueta: {sil:.3f}")   # más cerca de 1 = mejor
```

## Evaluación (métrica sugerida: coeficiente de silueta)
- **Silhouette score** (−1 a 1): >0.5 buena estructura, 0.25–0.5 débil.
- Complementos: `inertia_` (within-cluster SS), Calinski-Harabasz, Davies-Bouldin.
- **Perfilado de clusters:** describe cada grupo con `df.groupby("cluster").mean()` y
  ponle un "nombre de negocio" (ej. "clientes premium jóvenes").

## 🎁 BONUS Opción 1 (+2 pts)

### a) Método del codo (Elbow) para el k óptimo
```python
inercias, siluetas = [], []
K = range(2, 11)
for k in K:
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled)
    inercias.append(km.inertia_)
    siluetas.append(silhouette_score(X_scaled, km.labels_))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(K, inercias, "o-"); ax[0].set_title("Método del codo"); ax[0].set_xlabel("k")
ax[1].plot(K, siluetas, "o-"); ax[1].set_title("Silueta por k"); ax[1].set_xlabel("k")
plt.show()
```
Elige el `k` donde la inercia deja de caer bruscamente (el "codo") y/o la silueta es máxima.

### b) PCA para mejora y visualización
```python
from sklearn.decomposition import PCA
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print("Varianza explicada:", pca.explained_variance_ratio_.sum())

plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap="viridis", alpha=0.6)
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title("Clusters en espacio PCA"); plt.show()
```
Puedes además **entrenar KMeans sobre las componentes PCA** para reducir ruido y comparar la silueta.

---

# OPCIÓN 2 — Modelo Predictivo

Problema supervisado. Elige **clasificación** o **regresión** según el `target`.

## Split (siempre primero)
```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=y   # solo clasificación: mantiene proporción de clases
)
```

## 2A) Clasificación

### Modelos sugeridos
```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
```

### Métricas (usa varias)
```python
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, RocCurveDisplay)

y_pred = modelo.predict(X_test)
y_prob = modelo.predict_proba(X_test)[:, 1]

print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d"); plt.show()
```
> Con clases desbalanceadas, **NO uses accuracy sola**. Prioriza **F1, recall, ROC-AUC**.

## 2B) Regresión

### Modelos sugeridos
```python
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
```

### Métricas
```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

y_pred = modelo.predict(X_test)
print("MAE :", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R²  :", r2_score(y_test, y_pred))
```

## 🎁 BONUS Opción 2 (+2 pts)

### a) Balanceo de datos (si el target está desbalanceado)
```python
from imblearn.over_sampling import SMOTE
# ¡Solo sobre el TRAIN, nunca sobre el test!
sm = SMOTE(random_state=42)
X_train_bal, y_train_bal = sm.fit_resample(X_train, y_train)
print(y_train.value_counts(), "→", y_train_bal.value_counts())
```
Alternativas: `RandomUnderSampler`, `class_weight="balanced"` en el modelo.
> Lo correcto es un `imblearn.Pipeline` para que SMOTE ocurra dentro de la validación cruzada.

### b) Optimización de hiperparámetros
```python
from sklearn.model_selection import GridSearchCV   # o RandomizedSearchCV

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 5, 10, 20],
    "min_samples_split": [2, 5, 10],
}
grid = GridSearchCV(RandomForestClassifier(random_state=42),
                    param_grid, cv=5, scoring="f1", n_jobs=-1)
grid.fit(X_train, y_train)
print("Mejores params:", grid.best_params_)
print("Mejor score CV:", grid.best_score_)
mejor_modelo = grid.best_estimator_
```

---

## Interpretación final (recomendado, suma valor)
- **Importancia de variables** (`feature_importances_` o coeficientes).
- Comparar **modelo base vs modelo optimizado / balanceado** en una tabla.
- Conectar el resultado del modelo con los **hallazgos del EDA**.
- Limitaciones y próximos pasos.
