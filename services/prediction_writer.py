
import pandas as pd
from sqlalchemy import text

from services.database import engine


MODELO_F1 = "RandomForestRegressor_Final"
MODELO_F2 = "CatBoostClassifier_Final"


def guardar_predicciones(
    datos_f1,
    predicciones_f1,
    fecha_objetivo,
    datos_f2,
    predicciones_f2,
    fecha_observacion
):
    # Validar cantidades
    if len(datos_f1) != len(predicciones_f1):
        raise ValueError("La cantidad de predicciones F1 no coincide con sus características.")

    if len(datos_f2) != len(predicciones_f2):
        raise ValueError("La cantidad de predicciones F2 no coincide con sus características.")

    if datos_f1["anp_codi"].duplicated().any():
        raise ValueError("Existen ANP duplicadas en las características F1.")

    if datos_f2["anp_codi"].duplicated().any():
        raise ValueError("Existen ANP duplicadas en las características F2.")

    if pd.isna(predicciones_f1).any():
        raise ValueError("F1 contiene predicciones nulas.")

    if pd.isna(predicciones_f2).any():
        raise ValueError("F2 contiene predicciones nulas.")

    if not pd.Series(predicciones_f1).map(
        lambda x: pd.notna(x) and float(x) >= 0
    ).all():
        raise ValueError("F1 contiene predicciones negativas o inválidas.")

    niveles_validos = {"BAJO", "MODERADO", "ALTO", "CRÍTICO"}

    niveles = set(pd.Series(predicciones_f2).astype(str).str.upper())

    if not niveles.issubset(niveles_validos):
        raise ValueError("F2 contiene niveles de riesgo no reconocidos.")

    registros_f1 = [
        {
            "anp_codi": anp,
            "fecha_objetivo": fecha_objetivo,
            "hectareas_estimadas": float(prediccion),
            "modelo_utilizado": MODELO_F1
        }
        for anp, prediccion in zip(
            datos_f1["anp_codi"], predicciones_f1
        )
    ]

    registros_f2 = [
        {
            "anp_codi": anp,
            "fecha_observacion": fecha_observacion,
            "nivel_riesgo_estimado": str(prediccion).upper(),
            "modelo_utilizado": MODELO_F2
        }
        for anp, prediccion in zip(
            datos_f2["anp_codi"], predicciones_f2
        )
    ]

    # Reemplazar ambos conjuntos dentro de una sola transacción
    with engine.begin() as conn:

        conn.execute(text("""
            DELETE FROM predicciones_frente1
            WHERE fecha_objetivo = :fecha
              AND modelo_utilizado = :modelo
              AND anp_codi = ANY(:anps)
        """), {
            "fecha": fecha_objetivo,
            "modelo": MODELO_F1,
            "anps": [r["anp_codi"] for r in registros_f1]
        })

        conn.execute(text("""
            DELETE FROM predicciones_frente2
            WHERE fecha_observacion = :fecha
              AND modelo_utilizado = :modelo
              AND anp_codi = ANY(:anps)
        """), {
            "fecha": fecha_observacion,
            "modelo": MODELO_F2,
            "anps": [r["anp_codi"] for r in registros_f2]
        })

        conn.execute(text("""
            INSERT INTO predicciones_frente1 (
                anp_codi,
                fecha_objetivo,
                hectareas_estimadas,
                modelo_utilizado
            )
            VALUES (
                :anp_codi,
                :fecha_objetivo,
                :hectareas_estimadas,
                :modelo_utilizado
            )
        """), registros_f1)

        conn.execute(text("""
            INSERT INTO predicciones_frente2 (
                anp_codi,
                fecha_observacion,
                nivel_riesgo_estimado,
                modelo_utilizado
            )
            VALUES (
                :anp_codi,
                :fecha_observacion,
                :nivel_riesgo_estimado,
                :modelo_utilizado
            )
        """), registros_f2)

    return {
        "frente1": len(registros_f1),
        "frente2": len(registros_f2),
        "fecha_objetivo_f1": str(fecha_objetivo),
        "fecha_observacion_f2": str(fecha_observacion)
    }
