from datetime import date
from typing import Optional
import os
import io
import pandas as pd

from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import text

from services.database import engine
from services.data_ingestion import procesar_carga_csv

from services.feature_service import (
    obtener_features_frente1 as cargar_features_frente1,
    obtener_features_frente2 as cargar_features_frente2
)
from services.prediction_service import (
    predecir_frente1,
    predecir_frente2
)
from services.prediction_writer import guardar_predicciones
from services.threshold_service import (
    calcular_umbrales,
    guardar_configuracion,
    activar_configuracion
)
from uuid import UUID
from services.evaluation_service import evaluar_predicciones
# ============================================================
# MODELOS DE SOLICITUD
# ============================================================

class SolicitudPrediccion(BaseModel):
    fecha: date
    carga_id: UUID

class SolicitudUmbrales(BaseModel):
    periodo: str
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
# CARGA DE DATOS HISTÓRICOS
# ============================================================

@app.post(
    "/api/datos/cargar",
    tags=["Carga de Datos"]
)
def cargar_datos_historicos(
    archivo: UploadFile = File(...),
    modo_prueba: bool = Query(
        True,
        description=(
            "True: valida sin insertar. "
            "False: guarda los registros en Supabase."
        )
    ),
    es_prueba: bool = Query(
        True,
        description=(
            "Identifica una carga guardada como datos de prueba. "
            "Solo aplica cuando modo_prueba=False."
        )
    )
):
    """
    Recibe un CSV mensual, valida sus registros
    y permite probar o insertar los datos históricos.
    """

    # 1. Validar extensión
    if not archivo.filename or not archivo.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="El archivo debe tener formato CSV."
        )

    try:
        contenido = archivo.file.read()

        if not contenido:
            raise HTTPException(
                status_code=400,
                detail="El archivo está vacío."
            )

        # 2. Leer CSV
        try:
            datos = pd.read_csv(
                io.BytesIO(contenido),
                encoding="utf-8-sig"
            )

        except UnicodeDecodeError:
            raise HTTPException(
                status_code=400,
                detail="No se pudo leer el CSV. Verifica su codificación."
            )

        except pd.errors.EmptyDataError:
            raise HTTPException(
                status_code=400,
                detail="El archivo CSV no contiene datos."
            )

        except pd.errors.ParserError:
            raise HTTPException(
                status_code=400,
                detail="El archivo CSV tiene un formato inválido."
            )

        # 3. Validar o insertar según el modo seleccionado
        resultado = procesar_carga_csv(
            datos,
            modo_prueba=modo_prueba,
            nombre_archivo=archivo.filename,
            es_prueba=es_prueba
        )

        # 4. Obtener información de la carga
        resultado_insercion = resultado.get("resultado", {})
        carga_id = resultado_insercion.get("carga_id")

        # 5. Respuesta
        return {
            "estado": resultado["estado"],
            "mensaje": resultado["mensaje"],
            "archivo": archivo.filename,
            "modo_prueba": modo_prueba,
            "es_prueba": es_prueba,
            "carga_id": carga_id,
            "resultado": resultado
        }

    except HTTPException:
        raise

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error al procesar el archivo: {str(e)}"
        )

    finally:
        archivo.file.close()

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
# HISTORIAL DE CARGAS
# ============================================================

@app.get(
    "/api/datos/cargas",
    tags=["Carga de Datos"]
)
def obtener_historial_cargas():
    """
    Retorna el historial de archivos registrados en cargas_datos.
    """

    query = text("""
        SELECT
            id,
            nombre_archivo,
            fecha_periodo,
            es_prueba,
            estado,
            cantidad_registros
        FROM public.cargas_datos
        ORDER BY fecha_periodo DESC, id DESC
    """)

    with engine.connect() as conn:
        registros = conn.execute(query).mappings().all()

    return [
        dict(registro)
        for registro in registros
    ]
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
    ),
    ultimo_periodo: bool = Query(
        False,
        description="Mostrar únicamente el último periodo evaluado"
    )
):
    """Une las predicciones de ambos frentes por ANP y mes."""

    query = """
        SELECT *
        FROM public.vista_alertas_dashboard
        WHERE 1=1
    """
    params = {}

    if anp_codi:
        query += " AND anp_codi = :anp_codi"
        params["anp_codi"] = anp_codi

    if nivel_riesgo:
        query += " AND nivel_riesgo_estimado = :nivel_riesgo"
        params["nivel_riesgo"] = nivel_riesgo.upper()

    if ultimo_periodo:
        query += """
            AND fecha_evaluada = (
                SELECT MAX(fecha_evaluada)
                FROM public.vista_alertas_dashboard
            )
        """

    query += " ORDER BY prioridad_operativa, anp_nombre"

    df = pd.read_sql(
        text(query),
        engine,
        params=params
    )

    return df.to_dict(orient="records")


# ============================================================
# GESTIÓN DE UMBRALES DEL FRENTE 1
# ============================================================

@app.get(
    "/api/umbrales/configuracion-activa",
    tags=["Gestión de Umbrales F1"]
)
def obtener_configuracion_activa():
    """Retorna la configuración activa y sus 240 umbrales."""

    with engine.connect() as conn:

        configuracion = conn.execute(
            text("""
                SELECT *
                FROM configuraciones_umbrales_f1
                WHERE estado = 'ACTIVO'
                LIMIT 1
            """)
        ).mappings().first()

        if configuracion is None:
            raise HTTPException(
                status_code=404,
                detail="No existe una configuración activa de umbrales."
            )

        umbrales = conn.execute(
            text("""
                SELECT
                    anp_codi,
                    mes,
                    umbral_p75_ha,
                    n_observaciones
                FROM umbrales_f1
                WHERE configuracion_id = :id
                ORDER BY anp_codi, mes
            """),
            {"id": configuracion["id"]}
        ).mappings().all()

    return {
        "configuracion": dict(configuracion),
        "total_umbrales": len(umbrales),
        "umbrales": [dict(row) for row in umbrales]
    }


@app.get(
    "/api/umbrales/historial",
    tags=["Gestión de Umbrales F1"]
)
def obtener_historial_umbrales():
    """Retorna el historial de configuraciones de umbrales."""

    query = text("""
        SELECT
            c.*,
            COUNT(u.id) AS total_umbrales
        FROM configuraciones_umbrales_f1 c
        LEFT JOIN umbrales_f1 u
            ON c.id = u.configuracion_id
        GROUP BY c.id
        ORDER BY c.fecha_calculo DESC, c.id DESC
    """)

    with engine.connect() as conn:
        configuraciones = conn.execute(query).mappings().all()

    return [
        dict(configuracion)
        for configuracion in configuraciones
    ]


@app.post(
    "/api/umbrales/calcular",
    tags=["Gestión de Umbrales F1"]
)
def calcular_nueva_configuracion(solicitud: SolicitudUmbrales):
    """
    Calcula y guarda una nueva configuración histórica.
    No la activa automáticamente.
    """

    try:
        resultado_calculo = calcular_umbrales(
            solicitud.periodo
        )

        resultado_guardado = guardar_configuracion(
            resultado_calculo
        )

        return {
            "estado": "correcto",
            "mensaje": (
                "Configuración calculada y guardada "
                "como histórica. No está activa."
            ),
            "periodo": solicitud.periodo,
            "fecha_inicio": str(resultado_calculo["fecha_inicio"]),
            "fecha_fin": str(resultado_calculo["fecha_fin"]),
            "resultado": resultado_guardado
        }

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error al calcular los umbrales: {str(e)}"
        )


@app.post(
    "/api/umbrales/activar/{configuracion_id}",
    tags=["Gestión de Umbrales F1"]
)
def activar_nueva_configuracion(configuracion_id: int):
    """Activa una configuración previamente calculada."""

    try:
        resultado = activar_configuracion(configuracion_id)

        return {
            "estado": "correcto",
            "mensaje": "Configuración activada correctamente.",
            "resultado": resultado
        }

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error al activar la configuración: {str(e)}"
        )

# ============================================================
# EJECUCIÓN DE MODELOS Y ACTUALIZACIÓN DE PREDICCIONES
# ============================================================

@app.post("/api/predicciones/ejecutar", tags=["Ejecución de Modelos"])
def ejecutar_predicciones(solicitud: SolicitudPrediccion):
    """
    Ejecuta ambos modelos para una carga de datos específica.

    Frente 1: predice las hectáreas de deforestación del mes siguiente.
    Frente 2: clasifica el nivel de riesgo del mismo mes.
    """

    fecha = solicitud.fecha
    carga_id = solicitud.carga_id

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
        # 5. GUARDAR PREDICCIONES ASOCIADAS A LA CARGA
        # ----------------------------------------------------

        resultado = guardar_predicciones(
            datos_f1=datos_f1,
            predicciones_f1=predicciones_f1,
            fecha_objetivo=fecha_objetivo,
            datos_f2=datos_f2,
            predicciones_f2=predicciones_f2,
            fecha_observacion=fecha,
            carga_id=carga_id
        )

        return {
            "estado": "correcto",
            "mensaje": "Predicciones generadas y guardadas correctamente.",
            "fecha_observacion": str(fecha),
            "carga_id": str(carga_id),
            "resultado": resultado
        }

    except HTTPException:
        raise

    except ValueError as e:
        raise HTTPException(
            status_code=422,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error al ejecutar las predicciones: {str(e)}"
        )
