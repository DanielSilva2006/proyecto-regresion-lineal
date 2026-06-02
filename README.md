# Informe Técnico: Valoración Predictiva de Bienes Raíces mediante Regresión Lineal Múltiple

Este informe documenta el desarrollo de un modelo de aprendizaje supervisado de Regresión Lineal Múltiple para predecir precios inmobiliarios en el Distrito de Xindian, Nueva Taipéi (Taiwán), utilizando el dataset público **Real Estate Valuation** de la UCI.

---

## 1. Selección y Contexto del Dataset

### Origen de los Datos
Los datos provienen del repositorio de aprendizaje automático de la Universidad de California en Irvine (UCI).
*   **Fuente Oficial:** [UCI Machine Learning Repository - Real Estate Valuation Data Set](https://archive.ics.uci.edu/ml/datasets/Real+estate+valuation+data+set)
*   **Enlace de Descarga Directa:** [xlsx](https://archive.ics.uci.edu/ml/machine-learning-databases/00477/Real%20estate%20valuation%20data%20set.xlsx)

### Contexto del Problema
La determinación del valor comercial de las propiedades inmobiliarias suele ser un proceso complejo influenciado por factores estructurales, macroeconómicos y geográficos. En este estudio se analiza cómo influyen la antigüedad de la propiedad, la conectividad urbana (representada por la distancia al transporte público MRT), la concentración de comercios minoristas y la ubicación satelital exacta sobre el precio unitario del metro cuadrado.

El Distrito de Xindian ha experimentado una rápida urbanización y expansión del sistema de transporte masivo (MRT) en la zona metropolitana de Taipéi. Esto proporciona un caso de estudio idóneo para evaluar el impacto de la conectividad en el precio de la tierra.

### Descripción de las Variables

| Variable | Nombre de Columna | Tipo de Variable | Descripción | Unidad |
| :--- | :--- | :--- | :--- | :--- |
| **$X_1$** | `Fecha_Transaccion` | Numérico (Continuo) | Fecha de venta expresada en formato decimal. | Años (ej. 2013.250) |
| **$X_2$** | `Edad_Casa` | Numérico (Continuo) | Tiempo transcurrido desde la construcción del edificio. | Años |
| **$X_3$** | `Distancia_Metro` | Numérico (Continuo) | Distancia euclidiana o de red a la estación MRT más cercana. | Metros (m) |
| **$X_4$** | `Tiendas_Conveniencia`| Numérico (Entero) | Cantidad de tiendas de conveniencia en un radio caminable. | Unidades |
| **$X_5$** | `Latitud` | Numérico (Continuo) | Coordenada GPS latitudinal del inmueble. | Grados Decimales |
| **$X_6$** | `Longitud` | Numérico (Continuo) | Coordenada GPS longitudinal del inmueble. | Grados Decimales |
| **$Y$** | `Precio_Area` | **Variable Objetivo** | Precio de venta por unidad de área de la propiedad. | 10,000 NTD/Ping |

*Nota: La unidad de área utilizada tradicionalmente en el mercado taiwanés es el **Ping** ($1\text{ Ping} \approx 3.3\text{ metros cuadrados}$). La moneda es el **Nuevo Dólar de Taiwán** (NTD).*

---

## 2. Análisis Exploratorio de Datos (EDA)

Tras cargar el dataset en Python y limpiar las cabeceras, se obtuvieron las siguientes características estructurales:

### Dimensiones y Tipos de Datos
*   **Registros iniciales:** 414 observaciones.
*   **Columnas:** 7 variables de entrada y 1 variable objetivo.
*   **Tipos de datos:** Todas las variables son de tipo flotante (`float64`) o entero (`int64`), lo que confirma que el dataset es puramente cuantitativo y apto para regresión sin necesidad de codificación de categorías (One-Hot Encoding).

### Estadísticas Descriptivas Generales (Datos Originales)

| Estadística | Edad_Casa ($X_2$) | Distancia_Metro ($X_3$) | Tiendas_Conveniencia ($X_4$) | Latitud ($X_5$) | Longitud ($X_6$) | Precio_Area ($Y$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Media** | 17.71 | 1083.89 | 4.09 | 24.97 | 121.53 | 37.98 |
| **Desv. Est.**| 11.39 | 1262.11 | 2.95 | 0.012 | 0.014 | 13.61 |
| **Mínimo** | 0.00 | 23.38 | 0.00 | 24.93 | 121.47 | 7.60 |
| **25% (Q1)** | 9.02 | 289.32 | 1.00 | 24.96 | 121.53 | 27.70 |
| **Mediana** | 16.10 | 492.23 | 4.00 | 24.97 | 121.54 | 38.45 |
| **75% (Q3)** | 28.15 | 1454.28 | 6.00 | 24.98 | 121.54 | 46.60 |
| **Máximo** | 43.80 | 6488.02 | 10.00 | 25.01 | 121.57 | 117.50 |

### Análisis de Calidad de Datos
1.  **Valores Nulos:** No se detectaron valores ausentes o nulos en ninguna de las variables del dataset original, lo que simplifica la fase de imputación.
2.  **Duplicados:** No existen filas idénticas duplicadas en la matriz de diseño.

---

## 3. Definición de Variables y Justificación

### Variable Dependiente (Target)
*   **`Precio_Area` ($Y$):** Es la variable numérica que representa el valor de mercado normalizado. Se selecciona como target porque es el resultado final que los tasadores y compradores buscan predecir para evaluar la rentabilidad o valor justo de una transacción.

### Variables Independientes (Predictores)
*   **`Edad_Casa` ($X_2$):** Justificada por la depreciación física del inmueble. Las casas nuevas suelen tener mejores acabados, instalaciones modernas y menor costo de mantenimiento, lo que eleva su precio.
*   **`Distancia_Metro` ($X_3$):** Justificada por la accesibilidad de transporte. En grandes metrópolis, vivir cerca de una estación de metro reduce tiempos de traslado, lo que añade un valor premium al suelo.
*   **`Tiendas_Conveniencia` ($X_4$):** Representa la vitalidad comercial y conveniencia de la zona residencial inmediata (acceso a pie a víveres y servicios básicos).
*   **`Latitud` ($X_5$) y `Longitud` ($X_6$):** Representan la localización geográfica exacta en coordenadas cartesianas. Indican la pertenencia a sectores específicos dentro del distrito (zonas de alta plusvalía frente a periferias de menor costo).

### Justificación de Exclusiones
*   **`Fecha_Transaccion` ($X_1$):** Fue excluida del modelo. Esta variable representa el momento exacto en el que ocurrió la transacción. Si bien el factor temporal es relevante para series de tiempo debido a la inflación, en un intervalo corto de datos inmobiliarios suele añadir ruido y no constituye un atributo intrínseco del valor físico del suelo o edificación.

---

## 4. Preprocesamiento de Datos

### Tratamiento de Outliers
Los modelos basados en la optimización de mínimos cuadrados ordinarios (OLS) son altamente sensibles a valores atípicos, ya que el error se eleva al cuadrado y deforma la pendiente del hiperplano de regresión. Se aplicó el método del **Rango Intercuartílico (IQR)**:

$$IQR = Q_3 - Q_1$$
$$\text{Límite Inferior} = Q_1 - 1.5 \times IQR$$
$$\text{Límite Superior} = Q_3 + 1.5 \times IQR$$

Se analizaron y removieron valores atípicos en:
1.  **`Precio_Area`:** Se identificaron propiedades con precios atípicos extremadamente altos (máximos de hasta 117.50 NTD/Ping, cuando el 75% no superaba los 46.60 NTD/Ping). Tras aplicar IQR, se eliminaron 3 registros con precios sospechosamente inflados.
2.  **`Distancia_Metro`:** Se removieron propiedades ubicadas en la periferia rural del distrito a distancias extremas del metro (más de 3,200 metros), reduciendo el ruido de comportamiento no representativo del mercado urbano.

*   **Total de datos posterior a la limpieza:** 377 registros de los 414 originales (se removieron 37 filas en total).

### Escalado de Variables
Dado que las variables independientes operan en rangos numéricos dispares (edad en años va de 0 a 43, mientras que la distancia al metro va de 23 a 3,200 metros), se aplicó una estandarización de escala (`StandardScaler`):

$$z = \frac{x - \mu}{\sigma}$$

*   **Razón:** Facilita la estabilidad numérica durante la optimización matemática del algoritmo y permite una comparación directa del impacto de los coeficientes de regresión $\beta_i$. Una variable estandarizada con un coeficiente de mayor magnitud tendrá mayor peso relativo en la predicción final.

---

## 5. Construcción y Entrenamiento del Modelo

### Marco Teórico de Regresión Lineal Múltiple
La regresión lineal asume que la variable de salida es una combinación lineal de las variables de entrada más un término de error aleatorio $\epsilon$:

$$Y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \dots + \beta_k X_k + \epsilon$$

Donde la estimación del vector de parámetros $\hat{\beta}$ se realiza por el método de Mínimos Cuadrados Ordinarios (MCO):

$$\hat{\beta} = (X^T X)^{-1} X^T Y$$

### División de Datos
*   **Entrenamiento:** 80% (301 muestras)
*   **Prueba:** 20% (76 muestras)
*   *Semilla aleatoria:* `random_state = 42` para garantizar reproducibilidad.

### Ecuación General del Modelo Entrenado
Tras ajustar el modelo con `LinearRegression` de Scikit-Learn sobre las variables predictoras escaladas, se obtuvieron las siguientes estimaciones:

*   **Intercepto ($\beta_0$):** $37.5898$
*   **Coeficientes de características estandarizadas ($\beta_i$):**
    *   $\beta_1$ (`Edad_Casa` escalada): $-2.8988$
    *   $\beta_2$ (`Distancia_Metro` escalada): $-5.2530$
    *   $\beta_3$ (`Tiendas_Conveniencia` escalada): $+2.7302$
    *   $\beta_4$ (`Latitud` escalada): $+2.7214$
    *   $\beta_5$ (`Longitud` escalada): $+0.5050$

Por lo tanto, la ecuación empírica es:

$$\text{Precio\_Area} = 37.5898 - 2.8988(z_{\text{Edad}}) - 5.2530(z_{\text{Distancia}}) + 2.7302(z_{\text{Tiendas}}) + 2.7214(z_{\text{Latitud}}) + 0.5050(z_{\text{Longitud}})$$

---

## 6. Evaluación de Resultados

El modelo fue validado con el subconjunto de prueba independiente (20%), calculando las siguientes métricas estadísticas:

### Métricas de Evaluación

1.  **Error Absoluto Medio (MAE):**
    $$MAE = \frac{1}{n} \sum_{i=1}^n |y_i - \hat{y}_i| = 4.8872$$
    *Interpretación:* En promedio, las predicciones del modelo se desvían $\approx 4,887.2$ NTD por Ping respecto al precio real de la transacción.

2.  **Error Cuadrático Medio (MSE):**
    $$MSE = \frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2 = 37.7479$$
    *Interpretación:* Mide la varianza del error. Penaliza fuertemente a los errores de gran magnitud.

3.  **Raíz del Error Cuadrático Medio (RMSE):**
    $$RMSE = \sqrt{MSE} = 6.1439$$
    *Interpretación:* El error estándar del modelo es de $\approx 6,143.9$ NTD por Ping.

4.  **Coeficiente de Determinación ($R^2$):**
    $$R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2} = 0.6558$$
    *Interpretación:* El **65.58%** de la variación observada en el precio unitario de las viviendas en Xindian se explica linealmente mediante las 5 variables independientes empleadas.

### Diagnósticos Gráficos
En las fases de evaluación y en la página de resultados, se implementaron dos gráficas diagnósticas críticas:
*   **Predicciones vs Valores Reales:** Muestra una correlación lineal positiva clara concentrada en torno a la diagonal de identidad (predicción ideal), indicando buena capacidad predictiva.
*   **Análisis de Residuos:** Muestra que los errores se distribuyen de forma mayormente simétrica alrededor de $y=0$, sin patrones curvados pronunciados, validando los supuestos de linealidad y homocedasticidad básica.

---

## 7. Conclusiones y Discusión

### Hallazgos Clave
1.  **Conectividad como factor primordial:** La variable `Distancia_Metro` es el predictor de mayor impacto en el modelo ($\beta_2 = -5.2530$). Un incremento de una desviación estándar en la distancia al metro disminuye el precio de la propiedad en más de 52,530 NTD/Ping.
2.  **Efecto depreciación estructural:** La antigüedad del inmueble (`Edad_Casa`) muestra una relación inversa coherente con el precio ($\beta_1 = -2.8988$).
3.  **Comercio de proximidad:** Disponer de tiendas de conveniencia de fácil acceso peatonal (`Tiendas_Conveniencia`) eleva sustancialmente la tasación inmobiliaria ($\beta_3 = +2.7302$).

### Limitaciones del Modelo
*   **Supuesto de Linealidad:** El modelo presupone decaimientos lineales constantes. No obstante, variables como la distancia al transporte suelen exhibir comportamientos asintóticos (la devaluación se frena tras superar cierto umbral de metros).
*   **Omisión de factores intrínsecos:** No se cuenta con variables internas críticas como: metros cuadrados totales construidos, número de habitaciones, presencia de áreas comunes, acabados interiores, altura de la planta (piso) y la disponibilidad de cochera.

### Recomendaciones Futuras
1.  **Transformaciones no lineales:** Incorporar términos polinomiales o interacciones para modelar sinergias espaciales complejas.
2.  **Modelos Alternativos:** Experimentar con algoritmos basados en árboles como Random Forest Regressor o XGBoost para mejorar la precisión y tolerar relaciones altamente no lineales.
