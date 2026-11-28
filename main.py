
from datetime import date
from typing import Optional
import os
import pandas as pd

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import text

from services.database import engine
from services.feature_service import (
    obtener_features_frente1 as cargar_features_frente1,
    obtener_features_frente2 as cargar_features_frente2
)
from services.prediction_service import (
    predecir_frente1,
    predecir_frente2
)
from services.prediction_writer import guardar_predicciones


# ============================================================
# MODELOS DE SOLICITUD
# ============================================================

class SolicitudPrediccion(BaseModel):
    fecha: date


# ============================================================
# CONFIGURACIÓN DE FASTAPI
# ============================================================

app = FastAPI(
    title="BIODIVERSITY-GUARD-Predict API",
    description=(
        "API REST para conectar la Base de Datos PostgreSQL "
        "(Supabase) con los Modelos de IA y el Dashboard de Monitoreo."
    ),
    version="1.0.0"
)


# ============================================================
# CONFIGURACIÓN CORS
# ============================================================

origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ============================================================
# ESTADO DEL SISTEMA
# ============================================================

@app.get("/", tags=["Estado del Sistema"])
def verificar_estado():
    """Verifica la conexión activa entre la API y PostgreSQL en Supabase."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))

        return {
            "estado": "activo",
            "servicio": "BIODIVERSITY-GUARD-Predict API",
            "base_de_datos": "Conectada a Supabase (PostgreSQL)"
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error de conexión a BD: {str(e)}"
        )


# ============================================================
# CATÁLOGO Y DATOS HISTÓRICOS
# ============================================================

@app.get("/api/anp", tags=["Catálogo y Datos Históricos"])
def listar_anp():
    """Retorna las 31 Áreas Naturales Protegidas registradas."""
    df = pd.read_sql(
        "SELECT * FROM anp ORDER BY anp_codi",
        engine
    )
    return df.to_dict(orient="records")


@app.get("/api/historico", tags=["Catálogo y Datos Históricos"])
def obtener_datos_historicos(
    anp_codi: Optional[str] = Query(
        None,
        description="Filtrar por código de ANP (ej. BP01)"
    ),
    anio: Optional[int] = Query(
        None,
        description="Filtrar por año de reporte (2019-2023)"
    )
):
    """Retorna el historial consolidado (SERNANP + SENAMHI)."""

    query = "SELECT * FROM datos_historicos WHERE 1=1"
    params = {}

    if anp_codi:
        query += " AND anp_codi = :anp_codi"
        params["anp_codi"] = anp_codi

    if anio:
        query += " AND anio_reporte = :anio"
        params["anio"] = anio

    query += " ORDER BY fecha DESC, anp_codi ASC"

    df = pd.read_sql(
        text(query),
        engine,
        params=params
    )

    return df.to_dict(orient="records")


# ============================================================
# FEATURE STORE
# ============================================================

@app.get("/api/features/frente1", tags=["Módulo de IA (Feature Store)"])
def obtener_features_frente1(anp_codi: Optional[str] = None):
    """Provee los datos preprocesados para el Frente 1 (Regresión)."""

    query = "SELECT * FROM datos_frente1"
    params = {}

    if anp_codi:
        query += " WHERE anp_codi = :anp_codi"
        params["anp_codi"] = anp_codi

    query += " ORDER BY fecha_objetivo_f1, anp_codi"

    df = pd.read_sql(
        text(query),
        engine,
        params=params
    )

    return df.to_dict(orient="records")


@app.get("/api/features/frente2", tags=["Módulo de IA (Feature Store)"])
def obtener_features_frente2(anp_codi: Optional[str] = None):
    """Provee los datos preprocesados para el Frente 2 (Clasificación)."""

    query = "SELECT * FROM datos_frente2"
    params = {}

    if anp_codi:
        query += " WHERE anp_codi = :anp_codi"
        params["anp_codi"] = anp_codi

    query += " ORDER BY fecha, anp_codi"

    df = pd.read_sql(
        text(query),
        engine,
        params=params
    )

    return df.to_dict(orient="records")


# ============================================================
# PREDICCIONES PARA DASHBOARD
# ============================================================

@app.get("/api/predicciones/frente1", tags=["Predicciones para Dashboard"])
def obtener_predicciones_frente1(
    anp_codi: Optional[str] = Query(
        None,
        description="Código del ANP (ej. BP01)"
    ),
    mes: Optional[str] = Query(
        None,
        description="Fecha objetivo YYYY-MM-DD (ej. 2023-08-01)"
    )
):
    """Entrega las hectáreas de deforestación estimadas por Random Forest."""

    query = "SELECT * FROM predicciones_frente1 WHERE 1=1"
    params = {}

    if anp_codi:
        query += " AND anp_codi = :anp_codi"
        params["anp_codi"] = anp_codi

    if mes:
        query += " AND fecha_objetivo = :mes"
        params["mes"] = mes

    query += " ORDER BY fecha_objetivo DESC, hectareas_estimadas DESC"

    df = pd.read_sql(
        text(query),
        engine,
        params=params
    )

    return df.to_dict(orient="records")


@app.get("/api/predicciones/frente2", tags=["Predicciones para Dashboard"])
def obtener_predicciones_frente2(
    anp_codi: Optional[str] = Query(
        None,
        description="Código del ANP (ej. BP01)"
    ),
    nivel_riesgo: Optional[str] = Query(
        None,
        description="Filtrar por nivel (BAJO, MODERADO, ALTO, CRÍTICO)"
    )
):
    """Entrega la clasificación de riesgo estimada por CatBoost."""

    query = "SELECT * FROM predicciones_frente2 WHERE 1=1"
    params = {}

    if anp_codi:
        query += " AND anp_codi = :anp_codi"
        params["anp_codi"] = anp_codi

    if nivel_riesgo:
        query += " AND nivel_riesgo_estimado = :nivel_riesgo"
        params["nivel_riesgo"] = nivel_riesgo.upper()

    query += " ORDER BY fecha_observacion DESC, anp_codi ASC"

    df = pd.read_sql(
        text(query),
        engine,
        params=params
    )

    return df.to_dict(orient="records")


@app.get("/api/dashboard/alertas", tags=["Predicciones para Dashboard"])
def obtener_alertas_consolidadas(
    anp_codi: Optional[str] = Query(
        None,
        description="Filtrar por código de ANP"
    ),
    nivel_riesgo: Optional[str] = Query(
        None,
        description="Filtrar por riesgo (ej. CRÍTICO)"
    )
):
    """Une las predicciones de ambos frentes por ANP y mes."""

    query = "SELECT * FROM vista_alertas_dashboard WHERE 1=1"
    params = {}

    if anp_codi:
        query += " AND anp_codi = :anp_codi"
        params["anp_codi"] = anp_codi

    if nivel_riesgo:
        query += " AND nivel_riesgo_estimado = :nivel_riesgo"
        params["nivel_riesgo"] = nivel_riesgo.upper()

    df = pd.read_sql(
        text(query),
        engine,
        params=params
    )

    return df.to_dict(orient="records")


# ============================================================
# EJECUCIÓN DE MODELOS Y ACTUALIZACIÓN DE PREDICCIONES
# ============================================================

@app.post("/api/predicciones/ejecutar", tags=["Ejecución de Modelos"])
def ejecutar_predicciones(solicitud: SolicitudPrediccion):
    """
    Ejecuta ambos modelos para una fecha de observación.

    Frente 1: predice las hectáreas de deforestación del mes siguiente.
    Frente 2: clasifica el nivel de riesgo del mismo mes.
    """

    fecha = solicitud.fecha

    # Validar que la fecha corresponda al primer día del mes.
    if fecha.day != 1:
        raise HTTPException(
            status_code=400,
            detail="La fecha debe corresponder al primer día del mes."
        )

    try:
        # ----------------------------------------------------
        # 1. OBTENER CARACTERÍSTICAS
        # ----------------------------------------------------

        datos_f1 = cargar_features_frente1(fecha)
        datos_f2 = cargar_features_frente2(fecha)

        if datos_f1.empty or datos_f2.empty:
            raise HTTPException(
                status_code=404,
                detail=(
                    "No se encontraron características para "
                    "la fecha solicitada en ambos frentes."
                )
            )

        # ----------------------------------------------------
        # 2. VALIDAR CONJUNTOS DE ANP
        # ----------------------------------------------------

        if len(datos_f1) != 20 or len(datos_f2) != 20:
            raise HTTPException(
                status_code=422,
                detail="Se esperaban 20 ANP para cada modelo."
            )

        if set(datos_f1["anp_codi"]) != set(datos_f2["anp_codi"]):
            raise HTTPException(
                status_code=422,
                detail="Los conjuntos de ANP de ambos modelos no coinciden."
            )

        # ----------------------------------------------------
        # 3. EJECUTAR MODELOS
        # ----------------------------------------------------

        predicciones_f1 = predecir_frente1(datos_f1)
        predicciones_f2 = predecir_frente2(datos_f2)

        # ----------------------------------------------------
        # 4. CALCULAR FECHA OBJETIVO DEL FRENTE 1
        # ----------------------------------------------------

        fecha_objetivo = (
            pd.Timestamp(fecha) + pd.DateOffset(months=1)
        ).date()

        # ----------------------------------------------------
        # 5. GUARDAR PREDICCIONES EN SUPABASE
        # ----------------------------------------------------

        resultado = guardar_predicciones(
            datos_f1=datos_f1,
            predicciones_f1=predicciones_f1,
            fecha_objetivo=fecha_objetivo,
            datos_f2=datos_f2,
            predicciones_f2=predicciones_f2,
            fecha_observacion=fecha
        )

        return {
            "estado": "correcto",
            "mensaje": "Predicciones generadas y guardadas correctamente.",
            "fecha_observacion": str(fecha),
            "resultado": resultado
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error al ejecutar las predicciones: {str(e)}"
        )
