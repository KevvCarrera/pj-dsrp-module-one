# 02 — Análisis Exploratorio de Datos (EDA)

El EDA vale **7 puntos** (3 univariado + 2 bivariado + 2 multivariado) más **3 puntos de
hallazgos** = **10 de 20 puntos**. Es el corazón del proyecto. No te limites a graficar:
**interpreta cada gráfico con 1–3 frases debajo**.

## Vistazo inicial (antes de todo)

```python
df.shape
df.head()
df.info()            # tipos y no-nulos
df.describe(include="all").T   # estadísticos num y categóricos
df.isnull().sum()    # faltantes por columna
df.duplicated().sum()
df.nunique()         # cardinalidad
```

Clasifica tus columnas desde el inicio:
```python
num_cols = df.select_dtypes(include="number").columns.tolist()
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
```

---

## 1) Análisis Univariado (3 pts)

Analiza **una variable a la vez**. Objetivo: entender distribución, tendencia central,
dispersión y forma.

### Variables numéricas
- **Estadísticos:** media, mediana, desviación estándar, mín, máx, cuartiles, asimetría (skew), curtosis.
- **Gráficos:** histograma + KDE, boxplot.

```python
import matplotlib.pyplot as plt
import seaborn as sns

for col in num_cols:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
    sns.histplot(df[col], kde=True, ax=ax[0]); ax[0].set_title(f"Distribución de {col}")
    sns.boxplot(x=df[col], ax=ax[1]); ax[1].set_title(f"Boxplot de {col}")
    plt.tight_layout(); plt.show()
    print(f"{col}: skew={df[col].skew():.2f}, kurtosis={df[col].kurt():.2f}")
```

### Variables categóricas
- **Frecuencias:** `value_counts()` y proporciones.
- **Gráficos:** countplot / gráfico de barras.

```python
for col in cat_cols:
    print(df[col].value_counts(normalize=True))
    sns.countplot(y=col, data=df, order=df[col].value_counts().index)
    plt.title(f"Frecuencia de {col}"); plt.show()
```

**Qué interpretar:** ¿la variable es simétrica o sesgada? ¿hay una categoría dominante?
¿el rango tiene sentido físico? ¿hay valores imposibles (edad negativa, etc.)?

---

## 2) Análisis Bivariado (2 pts)

Relación **entre dos variables**. Elige los pares según tu pregunta de negocio o el `target`.

### Numérica vs Numérica
```python
sns.scatterplot(x="var_x", y="var_y", data=df)
print(df[["var_x", "var_y"]].corr())   # Pearson
```

### Numérica vs Categórica
```python
sns.boxplot(x="cat", y="num", data=df)      # o violinplot
df.groupby("cat")["num"].agg(["mean", "median"])
```

### Categórica vs Categórica
```python
tabla = pd.crosstab(df["cat_a"], df["cat_b"], normalize="index")
sns.heatmap(tabla, annot=True, fmt=".2f")
```

### Cada variable vs el target (clave en Opción 2)
- Clasificación: boxplots/violin por clase, tasa de la clase positiva por categoría.
- Regresión: scatter con línea de tendencia (`sns.regplot`).

**Qué interpretar:** ¿qué variables se relacionan con el objetivo? ¿la relación es
lineal, monótona, nula? ¿alguna categoría concentra el evento?

---

## 3) Análisis Multivariado (2 pts)

**Tres o más variables** simultáneamente.

### Matriz de correlación (heatmap)
```python
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Matriz de correlación"); plt.show()
```
Detecta **multicolinealidad** (|r| > 0.8) → candidatas a eliminar en selección de variables.

### Pairplot
```python
sns.pairplot(df, vars=num_cols[:5], hue="target")   # hue si hay target/categoría
```

### Otras técnicas multivariadas
- Scatter con color/tamaño por 3ª–4ª variable (`hue`, `size` en scatterplot).
- Barras agrupadas / facetas (`sns.catplot(..., col=...)`).
- (Avanzado) **PCA** para reducir a 2D y ver estructura — encaja con el bonus de Opción 1.

**Qué interpretar:** ¿qué variables están correlacionadas entre sí? ¿se ven grupos
naturales? ¿combinaciones de variables separan las clases?

---

## Hallazgos importantes (3 pts) — texto

Este puntaje es **por la redacción**, no por más gráficos. Al final del EDA (y/o debajo de
cada gráfico) redacta en **celdas Markdown** conclusiones tipo:

> - "El `MonthlyCharges` está sesgado a la derecha; los clientes que abandonan (`churn`)
>   tienen cargos mensuales mediana un 30% mayores."
> - "Existe fuerte correlación (r=0.85) entre `tenure` y `TotalCharges`, señal de
>   multicolinealidad; conservaremos solo una."
> - "La clase objetivo está desbalanceada (73% / 27%), lo que motivará una técnica de balanceo."

Estructura sugerida para la sección de hallazgos:
1. **Sobre la distribución** (del univariado).
2. **Sobre las relaciones** (del bivariado).
3. **Sobre la estructura conjunta / correlaciones** (del multivariado).
4. **Implicaciones para el modelado** (qué variables importan, qué problemas anticipas).

> **Regla de oro:** cada gráfico del notebook debe tener **al menos una frase de
> interpretación**. Gráficos sin comentario no suman a "hallazgos".
