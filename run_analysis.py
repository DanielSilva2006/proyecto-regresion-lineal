import os
import urllib.request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Configurar estilo visual de los gráficos
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16
})

def main():
    # Crear carpeta para assets si no existe
    assets_dir = os.path.join(os.getcwd(), 'assets')
    os.makedirs(assets_dir, exist_ok=True)
    print(f"Carpeta de recursos confirmada en: {assets_dir}")

    # 1. Carga del dataset
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00477/Real%20estate%20valuation%20data%20set.xlsx"
    local_filename = "Real_estate_valuation_data_set.xlsx"
    
    print(f"Descargando dataset desde {url}...")
    try:
        # Descarga local para asegurar estabilidad
        urllib.request.urlretrieve(url, local_filename)
        df = pd.read_excel(local_filename)
        print("Dataset cargado correctamente.")
    except Exception as e:
        print(f"Error al descargar/cargar el dataset desde UCI: {e}")
        print("Intentando cargar localmente si ya existe...")
        if os.path.exists(local_filename):
            df = pd.read_excel(local_filename)
            print("Cargado de archivo local exitoso.")
        else:
            raise FileNotFoundError("No se pudo obtener el dataset.")

    # 2. Análisis Inicial y renombrado de columnas
    print(f"\nDimensiones del dataset: {df.shape[0]} filas, {df.shape[1]} columnas")
    print("\nTipos de datos:")
    print(df.dtypes)
    
    # Renombrar columnas para facilitar el manejo en español y claridad
    # X1 transaction date, X2 house age, X3 distance to the nearest MRT station,
    # X4 number of convenience stores, X5 latitude, X6 longitude, Y house price of unit area
    nuevos_nombres = {
        'No': 'ID',
        'X1 transaction date': 'Fecha_Transaccion',
        'X2 house age': 'Edad_Casa',
        'X3 distance to the nearest MRT station': 'Distancia_Metro',
        'X4 number of convenience stores': 'Tiendas_Conveniencia',
        'X5 latitude': 'Latitud',
        'X6 longitude': 'Longitud',
        'Y house price of unit area': 'Precio_Area'
    }
    df = df.rename(columns=nuevos_nombres)
    df = df.drop(columns=['ID']) # Eliminar columna identificadora redundante
    
    print("\nColumnas renombradas:")
    print(df.columns.tolist())

    # Estadísticas descriptivas preliminares
    print("\nEstadísticas descriptivas:")
    print(df.describe())

    # Verificar valores faltantes y duplicados
    nulos = df.isnull().sum().sum()
    duplicados = df.duplicated().sum()
    print(f"\nValores faltantes totales: {nulos}")
    print(f"Filas duplicadas detectadas: {duplicados}")

    # Graficar distribución del precio antes de la limpieza
    plt.figure(figsize=(8, 5))
    sns.histplot(df['Precio_Area'], kde=True, color='#4f46e5', bins=30)
    plt.title('Distribución del Precio de Vivienda por Unidad de Área', pad=15)
    plt.xlabel('Precio por Unidad de Área (10,000 NTD/Ping)')
    plt.ylabel('Frecuencia')
    plt.tight_layout()
    plt.savefig(os.path.join(assets_dir, 'distribucion_precio.png'), dpi=300)
    plt.close()

    # 3. Preprocesamiento y Limpieza (Tratamiento de Outliers)
    # Analizamos outliers en la variable objetivo 'Precio_Area' y 'Distancia_Metro' usando el método IQR
    print("\n--- Limpieza de Outliers ---")
    outliers_resumen = {}
    for col in ['Precio_Area', 'Distancia_Metro', 'Edad_Casa']:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        limite_inferior = Q1 - 1.5 * IQR
        limite_superior = Q3 + 1.5 * IQR
        
        # Identificar
        cant_outliers = ((df[col] < limite_inferior) | (df[col] > limite_superior)).sum()
        outliers_resumen[col] = (limite_inferior, limite_superior, cant_outliers)
        print(f"Columna '{col}': Límites [{limite_inferior:.2f}, {limite_superior:.2f}] | Outliers detectados: {cant_outliers}")

    # Filtrar outliers basados principalmente en la variable Precio_Area y Distancia_Metro
    # para evitar distorsiones graves en la regresión lineal
    df_clean = df.copy()
    for col in ['Precio_Area', 'Distancia_Metro']:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        limite_inferior = Q1 - 1.5 * IQR
        limite_superior = Q3 + 1.5 * IQR
        df_clean = df_clean[(df_clean[col] >= limite_inferior) & (df_clean[col] <= limite_superior)]
        
    print(f"Dimensiones después de remover outliers: {df_clean.shape[0]} filas (se eliminaron {df.shape[0] - df_clean.shape[0]} filas)")

    # 4. Generar Matriz de Correlación
    plt.figure(figsize=(8, 6))
    corr_matrix = df_clean.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5,
                cbar_kws={"shrink": .8})
    plt.title('Matriz de Correlación de Variables (Datos Limpios)', pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(assets_dir, 'matriz_correlacion.png'), dpi=300)
    plt.close()

    # 5. Definición de Variables y División Entrenamiento/Prueba
    # Excluimos 'Fecha_Transaccion' ya que es temporal y no representa características físicas de la propiedad
    X = df_clean[['Edad_Casa', 'Distancia_Metro', 'Tiendas_Conveniencia', 'Latitud', 'Longitud']]
    y = df_clean['Precio_Area']

    print("\nVariables independientes seleccionadas:", X.columns.tolist())
    print("Variable dependiente (target):", y.name)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    print(f"Datos de Entrenamiento: {X_train.shape[0]} muestras")
    print(f"Datos de Prueba: {X_test.shape[0]} muestras")

    # Escalado de características
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Escalado de variables completado (StandardScaler).")

    # 6. Construcción y Entrenamiento del Modelo
    modelo = LinearRegression()
    modelo.fit(X_train_scaled, y_train)

    # Coeficientes
    intercepto = modelo.intercept_
    coeficientes = modelo.coef_
    
    print("\n--- Ecuación del Modelo de Regresión Lineal ---")
    ecuacion = f"Precio_Area = {intercepto:.4f}"
    for col, coef in zip(X.columns, coeficientes):
        ecuacion += f" + ({coef:.4f} * Scaled_{col})"
    print(ecuacion)

    # Imprimir coeficientes para informe
    print("\nCoeficientes por variable:")
    for col, coef in zip(X.columns, coeficientes):
        print(f" - {col}: {coef:.4f}")
    print(f" - Intercepto (Beta 0): {intercepto:.4f}")

    # 7. Predicciones y Evaluación
    y_pred = modelo.predict(X_test_scaled)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\n--- Métricas de Evaluación (Conjunto de Prueba) ---")
    print(f"Error Absoluto Medio (MAE): {mae:.4f}")
    print(f"Error Cuadrático Medio (MSE): {mse:.4f}")
    print(f"Raíz del Error Cuadrático Medio (RMSE): {rmse:.4f}")
    print(f"Coeficiente de Determinación (R²): {r2:.4f}")

    # 8. Gráficos de Evaluación
    # A. Predicciones vs Valores Reales
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.6, color='#2563eb', edgecolors='k')
    # Línea de 45 grados (identidad)
    lims = [
        np.min([plt.xlim()[0], plt.ylim()[0]]),  # min de ambos ejes
        np.max([plt.xlim()[1], plt.ylim()[1]]),  # max de ambos ejes
    ]
    plt.plot(lims, lims, 'r--', alpha=0.75, zorder=3, label='Línea de Identidad (Ideal)')
    plt.title('Comparación: Predicciones vs Valores Reales', pad=15)
    plt.xlabel('Valores Reales (Precio/Área)')
    plt.ylabel('Predicciones del Modelo (Precio/Área)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(assets_dir, 'predicciones_vs_reales.png'), dpi=300)
    plt.close()

    # B. Gráfico de Residuos
    residuos = y_test - y_pred
    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred, residuos, alpha=0.6, color='#10b981', edgecolors='k')
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.75)
    plt.title('Gráfico de Residuos vs Predicciones', pad=15)
    plt.xlabel('Predicciones del Modelo')
    plt.ylabel('Residuos (Errores)')
    plt.tight_layout()
    plt.savefig(os.path.join(assets_dir, 'grafico_residuos.png'), dpi=300)
    plt.close()

    print("\nGráficos guardados exitosamente en la carpeta 'assets/'.")
    print("Proceso completado con éxito.")

if __name__ == "__main__":
    main()
