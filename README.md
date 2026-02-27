# 📉 Telecom X — Predicción de Churn (Cancelación de Clientes)

Proyecto de Data Science enfocado en **analizar y predecir la cancelación de clientes (Churn)** para una empresa ficticia de telecomunicaciones llamada **Telecom X**.
Incluye **limpieza**, **EDA**, **visualizaciones**, **preprocesamiento**, **modelos de Machine Learning** y **evaluación** con métricas y curva ROC.

---

## 🧭 Objetivo

1. **Entender** qué variables se asocian a una mayor probabilidad de cancelación.
2. **Construir modelos predictivos** que estimen el riesgo de churn.
3. **Comparar** un modelo interpretable (Regresión Logística) vs un modelo no lineal (Random Forest).
4. Extraer **insights** accionables para estrategias de retención.

---

## 🗂️ Contenido del proyecto

* **Limpieza y normalización de categorías**

  * Estandarización de valores tipo `"No internet service" → "No"` en variables relacionadas a servicios.
* **EDA (Análisis exploratorio)**

  * Distribución de churn (conteos y %).
  * Crosstabs (tablas cruzadas) por variables categóricas para observar % de cancelación por categoría.
  * Boxplot y KDE para comparar `Tenure` según churn.
  * Matriz de correlación para variables numéricas.
* **Preprocesamiento para ML**

  * Separación `X` (features) / `y` (target).
  * Train/Test split con `stratify`.
  * `ColumnTransformer`:

    * Numéricas → `MinMaxScaler`
    * Categóricas → `OneHotEncoder(drop='if_binary', handle_unknown='ignore')`
* **Modelos**

  * Regresión Logística (`LogisticRegression(max_iter=1000)`)
  * Random Forest (`RandomForestClassifier(n_estimators=200, random_state=42)`)
* **Evaluación**

  * Accuracy, matriz de confusión, classification report, ROC-AUC.
  * Curva ROC guardada como imagen.

---

## 🧪 Tecnologías y librerías

* Python (pandas, numpy)
* Visualización: matplotlib, seaborn
* Machine Learning: scikit-learn

---

## 📁 Estructura sugerida del repositorio

> Puedes ajustar según cómo lo tengas hoy. Esta es una estructura “estándar” para portafolio.

```
telecom-x-churn/
│
├── notebooks/
│   └── telecom_x_churn.ipynb
│
├── visualizaciones/
│   └── roc_curve.png
│
├── data/                       # (opcional) si incluyes dataset
│   └── telecom_x.csv
│
├── README.md
└── requirements.txt
```

---

## ▶️ Cómo ejecutar el proyecto

### 1) Clonar repositorio

```
git clone <tu-repo>
cd telecom-x-churn
```

### 2) Crear entorno e instalar dependencias

**Opción venv**

```
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
.venv\Scripts\activate           # Windows
pip install -r requirements.txt
```

### 3) Abrir el notebook

```
jupyter notebook
```

o en VS Code / Google Colab.

---

## 📌 Resultados (resumen)

Los modelos se evaluaron utilizando:

* **Accuracy**
* **Matriz de confusión**
* **Precision / Recall / F1-score**
* **ROC-AUC**
* **Curva ROC**

Además, se analizaron **coeficientes** de la Regresión Logística para identificar variables con mayor influencia sobre la probabilidad de churn.

> ✅ Recomendación: agrega aquí tus resultados finales (valores de ROC-AUC y F1 de clase 1) cuando los tengas a mano.

---

## 🔍 Interpretación de outputs clave

* **Matriz de confusión**: permite ver falsos positivos (FP) y falsos negativos (FN).
  En churn suele ser crítico reducir **FN** (clientes que cancelan y el modelo no detecta).
* **ROC-AUC**: mide el poder de separación del modelo sin fijar un umbral único.
* **Coeficientes (Logística)**:

  * positivos ⇒ aumentan probabilidad de churn
  * negativos ⇒ reducen probabilidad de churn

---

## 🧾 Archivos generados

* `visualizaciones/roc_curve.png`: curva ROC del modelo (Regresión Logística).

---

## 🚀 Próximos pasos (mejoras posibles)

* Ajuste de hiperparámetros (`GridSearchCV` / `RandomizedSearchCV`).
* Evaluar **PR-AUC** (muy útil si hay desbalance).
* Probar `class_weight="balanced"` en Logistic Regression / Random Forest.
* Selección de umbral óptimo según costos de negocio (FN vs FP).
* Añadir interpretabilidad adicional (Permutation Importance / SHAP).

---

## 👩‍💻 Autora

**Danisa Stephania Paredes Denis**
Data Science (Junior) | Análisis de datos ambientales | Informes y visualización

---
