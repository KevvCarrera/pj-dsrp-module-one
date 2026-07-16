# 00 — Plan General y Mapeo a la Rúbrica

## Objetivo del proyecto

Elaborar un notebook `.ipynb` que muestre el desarrollo **completo** de una solución
analítica, desde la carga de datos hasta la implementación y evaluación de un modelo,
con **énfasis en el análisis exploratorio**.

## Mapeo de pasos a la rúbrica (20 pts + 2 bonus)

| # | Paso | Puntos | Documento guía |
|---|------|--------|----------------|
| 1 | Carga/importación del dataset (originalidad) | 2.0 | [01-dataset-sugerencias.md](01-dataset-sugerencias.md) |
| 2 | Análisis **univariado** | 3.0 | [02-analisis-exploratorio.md](02-analisis-exploratorio.md) |
| 3 | Análisis **bivariado** | 2.0 | [02-analisis-exploratorio.md](02-analisis-exploratorio.md) |
| 4 | Análisis **multivariado** | 2.0 | [02-analisis-exploratorio.md](02-analisis-exploratorio.md) |
| 5 | Limpieza / imputación de faltantes | 1.0 | [03-preprocesamiento.md](03-preprocesamiento.md) |
| 6 | Identificación y eliminación de outliers | 2.0 | [03-preprocesamiento.md](03-preprocesamiento.md) |
| 7 | Codificación de variables categóricas | 1.0 | [03-preprocesamiento.md](03-preprocesamiento.md) |
| 8 | Escalamiento de datos | 1.0 | [03-preprocesamiento.md](03-preprocesamiento.md) |
| 9 | Selección de variables | 0.5 | [03-preprocesamiento.md](03-preprocesamiento.md) |
| 10 | Entrenamiento del modelo + evaluación | 2.5 | [04-modelado.md](04-modelado.md) |
| 11 | Hallazgos importantes (texto) | 3.0 | [02-analisis-exploratorio.md](02-analisis-exploratorio.md) |
| **—** | **Subtotal obligatorio** | **20.0** | |
| B1 | **Bonus** (según opción elegida) | +2.0 | [04-modelado.md](04-modelado.md) |

### Bonus según camino

- **Opción 1 (Clustering):** método del codo (elbow) para el `k` óptimo + PCA para mejora y visualización.
- **Opción 2 (Predictivo):** método de balanceo de datos (si aplica) + optimización de hiperparámetros.

## Decisión clave: ¿Clustering o Predictivo?

| Criterio | Opción 1 — Clustering (KMeans) | Opción 2 — Predictivo |
|----------|-------------------------------|-----------------------|
| Requiere variable objetivo | No | Sí (target) |
| Métrica sugerida | Coef. de silueta | AUC/F1 (clasif.) o RMSE/R² (regr.) |
| Bonus | Elbow + PCA | Balanceo (SMOTE) + tuning |
| Cuándo usarla | Segmentación de clientes/países | Predecir churn, compra, precio, etc. |

**Recomendación:** si tu dataset tiene una variable objetivo clara y con clases desbalanceadas
(ej. churn, compra sí/no, fraude), ve por **Opción 2 (clasificación)** — el bonus de balanceo
y tuning es fácil de justificar y la narrativa de métricas es más rica. Si tu interés es
descubrir grupos sin etiqueta previa (segmentación), ve por **Opción 1**.

> Este plan documenta **ambos** caminos. Solo desarrolla uno en el notebook final.

## Flujo de trabajo recomendado

```
1. Setup e imports
2. Carga del dataset  ────────────────► (2 pts)
3. Vistazo inicial (shape, dtypes, head, info, describe)
4. EDA univariado  ───────────────────► (3 pts)
5. EDA bivariado   ───────────────────► (2 pts)
6. EDA multivariado ──────────────────► (2 pts)
7. Hallazgos (redactar en Markdown)  ─► (3 pts)
8. Limpieza + imputación  ────────────► (1 pt)
9. Outliers  ─────────────────────────► (2 pts)
10. Codificación categóricas  ────────► (1 pt)
11. Escalamiento  ────────────────────► (1 pt)
12. Selección de variables  ──────────► (0.5 pts)
13. [Bonus] Balanceo / Elbow+PCA
14. Modelo + evaluación  ─────────────► (2.5 pts)
15. [Bonus] Tuning / interpretación
16. Conclusiones finales
```

> **Nota de orden:** el EDA se hace **antes** de limpiar para poder detectar problemas.
> Pero el escalamiento, la codificación y el balanceo deben hacerse **después** del
> `train_test_split` (o dentro de un `Pipeline`) para evitar *data leakage*.

## Stack técnico

```python
pandas, numpy            # manipulación de datos
matplotlib, seaborn      # visualización
scikit-learn             # modelado, escalado, métricas, PCA
scipy                    # estadística, detección de outliers
imbalanced-learn (imblearn)  # SMOTE (solo Opción 2 bonus)
```

Instalación:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy imbalanced-learn
```

## Buenas prácticas de entrega

- Cada sección con una **celda Markdown** de encabezado que explique el "qué" y el "por qué".
- El notebook debe **ejecutarse de arriba a abajo sin errores** (Kernel → Restart & Run All).
- Fija semillas (`random_state=42`) para reproducibilidad.
- Comenta hallazgos **debajo** de cada gráfico, no solo al final.
- No dejes celdas de prueba/basura ni imports sin usar.
