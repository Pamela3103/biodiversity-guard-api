
import pandas as pd
from uuid import UUID
from sqlalchemy import text

from services.database import engine


MODELO_F1 = "RandomForestRegressor_Final"
MODELO_F2 = "CatBoostClassifier_Final"

CANTIDAD_ANP_ESPERADA = 20

NIVELES_VALIDOS = {
    "BAJO",
    "MODERADO",
    "ALTO",
    "CRÍTICO"
}


def validar_caracteristicas(datos, predicciones, nombre_frente):
    """
    Verifica que las características y predicciones
    correspondan a las 20 ANP, sin duplicados ni valores nulos.
    """

    if datos is None or len(datos) != CANTIDAD_ANP_ESPERADA:
        raise ValueError(
            f"{nombre_frente}: se esperaban "
            f"{CANTIDAD_ANP_ESPERADA} ANP."
        )

    if "anp_codi" not in datos.columns:
        raise ValueError(
            f"{nombre_frente}: falta la columna anp_codi."
        )

    if len(datos) != len(predicciones):
        raise ValueError(
            f"{nombre_frente}: la cantidad de predicciones "
            "no coincide con sus características."
        )

    if datos["anp_codi"].isna().any():
        raise ValueError(
            f"{nombre_frente}: existen códigos de ANP nulos."
        )

    if datos["anp_codi"].duplicated().any():
        raise ValueError(
            f"{nombre_frente}: existen ANP duplicadas."
        )

    if pd.isna(predicciones).any():
        raise ValueError(
            f"{nombre_frente}: existen predicciones nulas."
        )

    return set(datos["anp_codi"].astype(str))


def guardar_predicciones(
    datos_f1,
    predicciones_f1,
    fecha_objetivo,
    datos_f2,
    predicciones_f2,
    fecha_observacion,
    carga_id
):
    """
    Guarda las predicciones de ambos modelos asociadas
    a una carga específica.

    - No elimina predicciones anteriores.
    - Cada carga puede generar un único lote de predicciones.
    - Valida que la carga exista y corresponda al periodo.
    - Inserta ambos frentes dentro de una transacción.
    """

    try:
        carga_id = UUID(str(carga_id))
    except (ValueError, TypeError, AttributeError):
        raise ValueError("El carga_id proporcionado no es válido.")

    # --------------------------------------------------
    # 1. Validar características y cantidades
    # --------------------------------------------------

    anps_f1 = validar_caracteristicas(
        datos_f1,
        predicciones_f1,
        "Frente 1"
    )

    anps_f2 = validar_caracteristicas(
        datos_f2,
        predicciones_f2,
        "Frente 2"
    )

    if anps_f1 != anps_f2:
        raise ValueError(
            "Los frentes F1 y F2 no contienen las mismas 20 ANP."
        )

    # --------------------------------------------------
    # 2. Validar predicciones de F1
    # --------------------------------------------------

    predicciones_f1 = pd.Series(predicciones_f1)

    if not predicciones_f1.map(
        lambda x: pd.notna(x) and float(x) >= 0
    ).all():
        raise ValueError(
            "F1 contiene predicciones negativas o inválidas."
        )

    # --------------------------------------------------
    # 3. Validar predicciones de F2
    # --------------------------------------------------

    predicciones_f2 = pd.Series(predicciones_f2)

    niveles = predicciones_f2.astype(str).str.upper()

    if not niveles.isin(NIVELES_VALIDOS).all():
        raise ValueError(
            "F2 contiene niveles de riesgo no reconocidos."
        )

    # --------------------------------------------------
    # 4. Preparar registros F1
    # --------------------------------------------------

    registros_f1 = [
        {
            "carga_id": str(carga_id),
            "anp_codi": str(anp),
            "fecha_objetivo": fecha_objetivo,
            "hectareas_estimadas": float(prediccion),
            "modelo_utilizado": MODELO_F1
        }
        for anp, prediccion in zip(
            datos_f1["anp_codi"],
            predicciones_f1
        )
    ]

    # --------------------------------------------------
    # 5. Preparar registros F2
    # --------------------------------------------------

    registros_f2 = [
        {
            "carga_id": str(carga_id),
            "anp_codi": str(anp),
            "fecha_observacion": fecha_observacion,
            "nivel_riesgo_estimado": str(prediccion).upper(),
            "modelo_utilizado": MODELO_F2
        }
        for anp, prediccion in zip(
            datos_f2["anp_codi"],
            predicciones_f2
        )
    ]

    # --------------------------------------------------
    # 6. Validar carga e insertar ambos frentes
    # --------------------------------------------------

    with engine.begin() as conn:

        # Verificar que la carga exista, esté cargada
        # y corresponda al periodo solicitado.
        carga = conn.execute(
            text("""
                SELECT fecha_periodo, estado
                FROM public.cargas_datos
                WHERE id = CAST(:carga_id AS UUID)
            """),
            {"carga_id": str(carga_id)}
        ).mappings().first()

        if carga is None:
            raise ValueError(
                "No existe una carga de datos con el carga_id indicado."
            )

        if carga["estado"] != "CARGADO":
            raise ValueError(
                "La carga de datos no se encuentra en estado CARGADO."
            )

        if carga["fecha_periodo"] != fecha_observacion:
            raise ValueError(
                "La fecha de observación no coincide con el periodo "
                "de la carga seleccionada."
            )

        # Evitar generar más de un lote por carga.
        predicciones_existentes = conn.execute(
            text("""
                SELECT
                    EXISTS (
                        SELECT 1
                        FROM public.predicciones_frente1
                        WHERE carga_id = CAST(:carga_id AS UUID)
                    )
                    OR
                    EXISTS (
                        SELECT 1
                        FROM public.predicciones_frente2
                        WHERE carga_id = CAST(:carga_id AS UUID)
                    )
            """),
            {"carga_id": str(carga_id)}
        ).scalar()

        if predicciones_existentes:
            raise ValueError(
                "Esta carga ya tiene predicciones asociadas. "
                "No se generará un segundo lote."
            )

        # Insertar predicciones F1.
        conn.execute(
            text("""
                INSERT INTO public.predicciones_frente1 (
                    carga_id,
                    anp_codi,
                    fecha_ejecucion,
                    fecha_objetivo,
                    hectareas_estimadas,
                    modelo_utilizado
                )
                VALUES (
                    CAST(:carga_id AS UUID),
                    :anp_codi,
                    CURRENT_TIMESTAMP,
                    :fecha_objetivo,
                    :hectareas_estimadas,
                    :modelo_utilizado
                )
            """),
            registros_f1
        )

        # Insertar predicciones F2.
        conn.execute(
            text("""
                INSERT INTO public.predicciones_frente2 (
                    carga_id,
                    anp_codi,
                    fecha_ejecucion,
                    fecha_observacion,
                    nivel_riesgo_estimado,
                    modelo_utilizado
                )
                VALUES (
                    CAST(:carga_id AS UUID),
                    :anp_codi,
                    CURRENT_TIMESTAMP,
                    :fecha_observacion,
                    :nivel_riesgo_estimado,
                    :modelo_utilizado
                )
            """),
            registros_f2
        )

    return {
        "carga_id": str(carga_id),
        "frente1": len(registros_f1),
        "frente2": len(registros_f2),
        "fecha_objetivo_f1": str(fecha_objetivo),
        "fecha_observacion_f2": str(fecha_observacion),
        "estado": "Predicciones guardadas correctamente"
    }
