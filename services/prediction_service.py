
import pandas as pd

from services.model_loader import cargar_modelos


# ==================================================
# 1. CARGA DE MODELOS FINALES
# ==================================================

MODELOS = cargar_modelos()

modelo_f1 = MODELOS["modelo_f1"]
preprocesador_f1 = MODELOS["preprocesador_f1"]

modelo_f2 = MODELOS["modelo_f2"]
preprocesador_f2 = MODELOS["preprocesador_f2"]


# ==================================================
# 2. VARIABLES PREDICTORAS
# ==================================================

PREDICTORAS_F1 = [
    "AREA_DEFO_TOTAL",
    "AREA_MES_ANTERIOR",
    "AREA_PROM_3M",
    "ILEGAL_HA",
    "NUM_EVENTOS",
    "TEMP_MEDIA",
    "HR_MEDIA",
    "PRECIPITACION_MENSUAL",
    "SECA_MES_ACTUAL",
    "SECA_MES_SIGUIENTE",
    "DISTANCIA_VIAS_ACCESO_KM",
    "POBLACION_CERCANA",
    "COBERTURA_BOSQUE_HA",
    "CATEGORIA",
]

PREDICTORAS_F2 = [
    "AREA_MES_ANTERIOR",
    "ILEGAL_HA",
    "NUM_EVENTOS",
    "TEMP_MEDIA",
    "HR_MEDIA",
    "PRECIPITACION_MENSUAL",
    "SECA_MES_ACTUAL",
    "POBLACION_CERCANA",
    "COBERTURA_BOSQUE_HA",
    "CATEGORIA",
]

# Orden real de salida del preprocesador F2:
# primero las 8 variables numéricas y luego las 2 categóricas.
COLUMNAS_PROCESADAS_F2 = [
    "AREA_MES_ANTERIOR",
    "ILEGAL_HA",
    "NUM_EVENTOS",
    "TEMP_MEDIA",
    "HR_MEDIA",
    "PRECIPITACION_MENSUAL",
    "POBLACION_CERCANA",
    "COBERTURA_BOSQUE_HA",
    "SECA_MES_ACTUAL",
    "CATEGORIA",
]

CATEGORICAS_F2 = [
    "SECA_MES_ACTUAL",
    "CATEGORIA",
]


# ==================================================
# 3. VALIDACIÓN DE COLUMNAS
# ==================================================

def validar_columnas(datos, predictoras):
    """
    Comprueba que estén presentes todas las variables
    requeridas por el modelo.
    """

    faltantes = [
        columna
        for columna in predictoras
        if columna not in datos.columns
    ]

    if faltantes:
        raise ValueError(
            f"Faltan variables necesarias: {faltantes}"
        )


# ==================================================
# 4. FRENTE 1 - REGRESIÓN
# ==================================================

def predecir_frente1(datos):
    """
    Predice la superficie deforestada del siguiente mes
    para cada ANP.
    """

    validar_columnas(datos, PREDICTORAS_F1)

    X = datos[PREDICTORAS_F1].copy()

    # Aplicar el preprocesamiento entrenado.
    X_procesado = preprocesador_f1.transform(X)

    # Generar predicciones.
    predicciones = modelo_f1.predict(X_procesado)

    return predicciones.reshape(-1)


# ==================================================
# 5. FRENTE 2 - CLASIFICACIÓN
# ==================================================

def predecir_frente2(datos):
    """
    Clasifica el nivel de riesgo de cada ANP.
    """

    validar_columnas(datos, PREDICTORAS_F2)

    X = datos[PREDICTORAS_F2].copy()

    # Aplicar el preprocesamiento entrenado.
    X_procesado = preprocesador_f2.transform(X)

    # Asignar los nombres y el orden exacto
    # que espera el modelo CatBoost.
    X_procesado = pd.DataFrame(
        X_procesado,
        columns=COLUMNAS_PROCESADAS_F2,
        index=X.index
    )

    # Convertir las variables categóricas a strings,
    # reproduciendo exactamente el formato del entrenamiento.
    for columna in CATEGORICAS_F2:
        X_procesado[columna] = (
            X_procesado[columna]
            .astype(int)
            .astype(str)
        )

    # Verificar compatibilidad con CatBoost.
    if X_procesado.columns.tolist() != modelo_f2.feature_names_:
        raise ValueError(
            "El orden o los nombres de las variables "
            "no coinciden con los esperados por CatBoost."
        )

    # Generar predicciones.
    predicciones = modelo_f2.predict(X_procesado)

    return predicciones.reshape(-1)
