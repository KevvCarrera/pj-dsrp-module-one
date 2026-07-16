# 05 — Estructura del Notebook (celda por celda)

Plantilla para `notebook_proyecto_final.ipynb`. Alterna celdas **Markdown** (encabezados y
explicaciones) con celdas **de código**. Los `[MD]` son Markdown; `[PY]` son código.

---

### Portada
- `[MD]` **Título del proyecto**, tu nombre, fecha, curso DSRP.
- `[MD]` Resumen: problema, dataset elegido, tipo de solución (clustering/predictivo).

### 0. Setup
- `[PY]` Imports (pandas, numpy, matplotlib, seaborn, sklearn, scipy…).
- `[PY]` Config: `sns.set_theme()`, `pd.set_option`, `RANDOM_STATE = 42`.

### 1. Carga del dataset (2 pts)
- `[MD]` Fuente + enlace + **diccionario de variables** + descripción del problema.
- `[PY]` `df = pd.read_csv(...)`, `df.shape`, `df.head()`.
- `[PY]` `df.info()`, `df.describe(include="all").T`.

### 2. Análisis Univariado (3 pts)
- `[MD]` Objetivo del análisis univariado.
- `[PY]` Separar `num_cols` / `cat_cols`.
- `[PY]` Histogramas + boxplots (numéricas) con skew/kurtosis.
- `[PY]` Countplots + frecuencias (categóricas).
- `[MD]` **Interpretaciones** debajo de cada bloque.

### 3. Análisis Bivariado (2 pts)
- `[MD]` Preguntas que se responden.
- `[PY]` Scatter (num-num) + correlaciones puntuales.
- `[PY]` Boxplots (num-cat), crosstab/heatmap (cat-cat).
- `[PY]` Cada variable vs `target` (si Opción 2).
- `[MD]` **Interpretaciones**.

### 4. Análisis Multivariado (2 pts)
- `[PY]` Heatmap de matriz de correlación.
- `[PY]` Pairplot (con `hue` si aplica).
- `[MD]` Detección de multicolinealidad e **interpretaciones**.

### 5. 🟢 Hallazgos importantes (3 pts)
- `[MD]` Sección redactada: distribución, relaciones, estructura conjunta, implicaciones
  para el modelado. (Ver [02-analisis-exploratorio.md](02-analisis-exploratorio.md).)

### 6. Limpieza / Imputación (1 pt)
- `[PY]` Diagnóstico de faltantes y duplicados.
- `[PY]` Imputación / eliminación + justificación en `[MD]`.

### 7. Outliers (2 pts)
- `[PY]` Detección (IQR / z-score).
- `[PY]` Decisión y aplicación (eliminar/capar/conservar) + `[MD]` justificación.

### 8. Codificación categóricas (1 pt)
- `[PY]` One-Hot / Ordinal / binaria según el caso.

### 9. Escalamiento (1 pt)
- `[PY]` `train_test_split` primero (Opción 2), luego `StandardScaler` (`fit` en train).

### 10. Selección de variables (0.5 pts)
- `[PY]` Método elegido (correlación / SelectKBest / importancia) + `[MD]` qué se quitó.

### 11. 🎁 Bonus preparación (según opción)
- Opción 1: nada aquí (el elbow va en modelado).
- Opción 2: `[PY]` SMOTE u otro balanceo (solo train).

### 12. Modelo + Evaluación (2.5 pts)
- **Opción 1:** `[PY]` KMeans + silhouette + perfilado de clusters.
- **Opción 2:** `[PY]` entrenar modelo(s) + métricas múltiples + matriz de confusión / residuos.
- `[MD]` Lectura de resultados.

### 13. 🎁 Bonus modelado (+2 pts)
- **Opción 1:** `[PY]` método del codo + PCA (visualización 2D).
- **Opción 2:** `[PY]` GridSearchCV/RandomizedSearch + comparación base vs tuneado.

### 14. Conclusiones
- `[MD]` Síntesis: qué resolviste, qué encontró el modelo, cómo se conecta con el EDA,
  limitaciones y próximos pasos.

---

## Checklist de calidad del notebook
- [ ] Corre completo con **Kernel → Restart & Run All** sin errores.
- [ ] Todas las celdas de gráfico tienen interpretación en Markdown.
- [ ] `random_state=42` en todo lo estocástico.
- [ ] Sin imports sin usar ni celdas de prueba.
- [ ] Preprocesamiento hecho **después** del split (Opción 2) → sin data leakage.
- [ ] Archivo final nombrado y ubicado según lo pedido.
