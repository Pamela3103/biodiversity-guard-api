
from pathlib import Path
import os
import json
import joblib

from catboost import CatBoostClassifier


# ==================================================
# 1. UBICACIÓN DE LOS MODELOS
# ==================================================

# Directorio raíz del repositorio biodiversity-guard-api
API_DIR = Path(__file__).resolve().parents[1]

# Directorio de los modelos finales
MODELS_DIR = Path(
    os.getenv(
        "MODELS_DIR",
        str(API_DIR / "models" / "final")
    )
)


# ==================================================
# 2. CARGA DE MODELOS
# ==================================================

def cargar_modelos():
    """
    Carga los modelos finales, sus preprocesadores
    y las métricas de evaluación.
    """

    # Rutas de los archivos
    ruta_modelo_f1 = MODELS_DIR / "modelo_f1_random_forest.pkl"
    ruta_preprocesador_f1 = MODELS_DIR / "preprocesador_f1.pkl"

    ruta_modelo_f2 = MODELS_DIR / "modelo_f2_catboost.cbm"
    ruta_preprocesador_f2 = MODELS_DIR / "preprocesador_f2.pkl"

    ruta_metricas = MODELS_DIR / "metricas_finales.json"

    # Verificar existencia de los archivos
    archivos = [
        ruta_modelo_f1,
        ruta_preprocesador_f1,
        ruta_modelo_f2,
        ruta_preprocesador_f2,
        ruta_metricas,
    ]

    for archivo in archivos:
        if not archivo.exists():
            raise FileNotFoundError(
                f"No se encontró el archivo necesario: {archivo}"
            )

    # Cargar F1
    modelo_f1 = joblib.load(ruta_modelo_f1)

    preprocesador_f1 = joblib.load(
        ruta_preprocesador_f1
    )

    # Cargar F2
    modelo_f2 = CatBoostClassifier()

    modelo_f2.load_model(
        str(ruta_modelo_f2)
    )

    preprocesador_f2 = joblib.load(
        ruta_preprocesador_f2
    )

    # Cargar métricas
    with open(
        ruta_metricas,
        "r",
        encoding="utf-8"
    ) as archivo:
        metricas = json.load(archivo)

    return {
        "modelo_f1": modelo_f1,
        "preprocesador_f1": preprocesador_f1,
        "modelo_f2": modelo_f2,
        "preprocesador_f2": preprocesador_f2,
        "metricas": metricas,
    }


# ==================================================
# 3. PRUEBA DE CARGA
# ==================================================

if __name__ == "__main__":

    modelos = cargar_modelos()

    print("MODELOS CARGADOS CORRECTAMENTE")
    print("--------------------------------")

    print("F1:", type(modelos["modelo_f1"]).__name__)

    print(
        "Preprocesador F1:",
        type(modelos["preprocesador_f1"]).__name__
    )

    print("F2:", type(modelos["modelo_f2"]).__name__)

    print(
        "Preprocesador F2:",
        type(modelos["preprocesador_f2"]).__name__
    )

    print(
        "Métricas finales:",
        "cargadas"
    )

    print("\nModelos ubicados en:")
    print(MODELS_DIR)
