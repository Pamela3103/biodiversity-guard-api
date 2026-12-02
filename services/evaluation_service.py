
import pandas as pd
from sqlalchemy import text

from services.database import engine


def evaluar_predicciones(fecha_carga):
    """
    Evalúa las predicciones pendientes de F1 y F2
    utilizando los datos históricos disponibles.

    F1: compara hectáreas estimadas con hectáreas reales.
    F2: compara el riesgo estimado con el riesgo calculado
        mediante las reglas del sistema.

    No modifica ni elimina predicciones originales.
    No duplica evaluaciones existentes.
    """

    resultados = {
        "frente1": 0,
        "frente2": 0
    }

    # Normalizar fecha
    fecha_carga = pd.Timestamp(fecha_carga).date()

    with engine.begin() as conn:

        # ==================================================
        # 1. EVALUAR FRENTE 1
        # ==================================================

        registros_f1 = conn.execute(
            text("""
                SELECT
                    p.id AS prediccion_id,
                    p.anp_codi,
                    p.fecha_objetivo,
                    p.hectareas_estimadas,
                    p.carga_id AS carga_id_prediccion,
                    h.area_defo_total AS valor_real,
                    h.carga_id AS carga_id_real
                FROM public.predicciones_frente1 p
                INNER JOIN public.datos_historicos h
                    ON h.anp_codi = p.anp_codi
                    AND h.fecha = p.fecha_objetivo
                WHERE p.fecha_objetivo = :fecha
                  AND NOT EXISTS (
                      SELECT 1
                      FROM public.evaluaciones_modelos e
                      WHERE e.prediccion_f1_id = p.id
                  )
            """),
            {"fecha": fecha_carga}
        ).mappings().all()

        for registro in registros_f1:

            valor_predicho = float(
                registro["hectareas_estimadas"]
            )

            valor_real = float(
                registro["valor_real"]
            )

            conn.execute(
                text("""
                    INSERT INTO public.evaluaciones_modelos (
                        tipo_modelo,
                        anp_codi,
                        periodo_evaluado,
                        prediccion_f1_id,
                        valor_predicho_numerico,
                        valor_real_numerico,
                        error_absoluto,
                        carga_id_prediccion,
                        carga_id_real
                    )
                    VALUES (
                        'F1',
                        :anp_codi,
                        :periodo,
                        :prediccion_id,
                        :predicho,
                        :real,
                        :error,
                        :carga_prediccion,
                        :carga_real
                    )
                    ON CONFLICT DO NOTHING
                """),
                {
                    "anp_codi": registro["anp_codi"],
                    "periodo": registro["fecha_objetivo"],
                    "prediccion_id": registro["prediccion_id"],
                    "predicho": valor_predicho,
                    "real": valor_real,
                    "error": abs(valor_predicho - valor_real),
                    "carga_prediccion": registro["carga_id_prediccion"],
                    "carga_real": registro["carga_id_real"]
                }
            )

            resultados["frente1"] += 1

        # ==================================================
        # 2. EVALUAR FRENTE 2
        # ==================================================

        registros_f2 = conn.execute(
            text("""
                SELECT
                    p.id AS prediccion_id,
                    p.anp_codi,
                    p.fecha_observacion,
                    p.nivel_riesgo_estimado,
                    p.carga_id AS carga_id_prediccion,
                    h.nivel_riesgo AS valor_real,
                    h.carga_id AS carga_id_real
                FROM public.predicciones_frente2 p
                INNER JOIN public.datos_historicos h
                    ON h.anp_codi = p.anp_codi
                    AND h.fecha = p.fecha_observacion
                WHERE p.fecha_observacion <= :fecha
                  AND h.nivel_riesgo IS NOT NULL
                  AND NOT EXISTS (
                      SELECT 1
                      FROM public.evaluaciones_modelos e
                      WHERE e.prediccion_f2_id = p.id
                  )
            """),
            {"fecha": fecha_carga}
        ).mappings().all()

        for registro in registros_f2:

            valor_predicho = str(
                registro["nivel_riesgo_estimado"]
            ).upper()

            valor_real = str(
                registro["valor_real"]
            ).upper()

            conn.execute(
                text("""
                    INSERT INTO public.evaluaciones_modelos (
                        tipo_modelo,
                        anp_codi,
                        periodo_evaluado,
                        prediccion_f2_id,
                        valor_predicho_categoria,
                        valor_real_categoria,
                        acierto,
                        carga_id_prediccion,
                        carga_id_real
                    )
                    VALUES (
                        'F2',
                        :anp_codi,
                        :periodo,
                        :prediccion_id,
                        :predicho,
                        :real,
                        :acierto,
                        :carga_prediccion,
                        :carga_real
                    )
                    ON CONFLICT DO NOTHING
                """),
                {
                    "anp_codi": registro["anp_codi"],
                    "periodo": registro["fecha_observacion"],
                    "prediccion_id": registro["prediccion_id"],
                    "predicho": valor_predicho,
                    "real": valor_real,
                    "acierto": valor_predicho == valor_real,
                    "carga_prediccion": registro["carga_id_prediccion"],
                    "carga_real": registro["carga_id_real"]
                }
            )

            resultados["frente2"] += 1

    return {
        "estado": "correcto",
        "fecha_carga": str(fecha_carga),
        "evaluaciones": resultados,
        "total": resultados["frente1"] + resultados["frente2"]
    }
