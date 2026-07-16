# 06 — Checklist de Autoevaluación (Rúbrica)

Marca cada ítem antes de entregar. El puntaje entre paréntesis es el máximo por paso.

## Obligatorio (20 pts)

- [ ] **(2.0) Carga del dataset** — dataset original (no Titanic/Iris), fuente citada,
      diccionario de variables, `shape`/`head`/`info`/`describe`.
- [ ] **(3.0) Análisis univariado** — numéricas (histograma+boxplot+estadísticos) y
      categóricas (frecuencias+countplot), con interpretaciones.
- [ ] **(2.0) Análisis bivariado** — pares num-num, num-cat, cat-cat y/o vs target, interpretados.
- [ ] **(2.0) Análisis multivariado** — heatmap de correlación + pairplot u otra técnica ≥3 variables.
- [ ] **(1.0) Limpieza / imputación** — faltantes y duplicados tratados y justificados.
- [ ] **(2.0) Outliers** — detección (IQR/z-score) y decisión justificada.
- [ ] **(1.0) Codificación categóricas** — One-Hot/Ordinal/binaria según corresponda.
- [ ] **(1.0) Escalamiento** — StandardScaler/MinMax/Robust, `fit` solo en train.
- [ ] **(0.5) Selección de variables** — método aplicado y variables descartadas justificadas.
- [ ] **(2.5) Modelo + evaluación** — entrenado + ≥1 métrica (idealmente varias).
- [ ] **(3.0) Hallazgos importantes** — sección textual con conclusiones del EDA.

**Subtotal: ____ / 20**

## Bonus (+2 pts) — según la opción elegida

### Si Opción 1 (Clustering)
- [ ] Método del codo (elbow) para el `k` óptimo.
- [ ] PCA para mejora del resultado y visualización 2D.

### Si Opción 2 (Predictivo)
- [ ] Método de balanceo (SMOTE/undersampling/class_weight) — si el target lo requiere.
- [ ] Optimización de hiperparámetros (GridSearchCV/RandomizedSearchCV).

**Bonus: ____ / 2**

## Calidad general (no puntúa aparte, pero evita descuentos)
- [ ] Notebook corre completo sin errores (Restart & Run All).
- [ ] Cada gráfico tiene interpretación escrita.
- [ ] Sin data leakage (preprocesamiento tras el split / dentro de Pipeline).
- [ ] Reproducible (`random_state=42`).
- [ ] Código limpio, sin celdas basura ni imports sin usar.
- [ ] Conclusión final que conecta EDA ↔ modelo.

**TOTAL ESTIMADO: ____ / 22**

---

## Errores comunes que restan puntos
1. Usar un dataset sobreexplotado → pierdes originalidad.
2. Graficar sin interpretar → pierdes "hallazgos" (3 pts).
3. Escalar/imputar antes del split → data leakage.
4. Usar solo `accuracy` con clases desbalanceadas.
5. Eliminar demasiados outliers sin justificar.
6. No fijar `random_state` → resultados no reproducibles.
7. Olvidar `n_init` en KMeans o no escalar antes de KMeans/PCA.
