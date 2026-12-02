
import pandas as pd
from sqlalchemy import text

from services.database import engine


# ============================================================
# CONFIGURACIÓN
# ============================================================

ANP_MODELO = [
    "BP01", "BP02", "BP04",
    "PN01", "PN02", "PN04", "PN05", "PN10",
    "RC01", "RC02", "RC05", "RC06", "RC07", "RC08", "RC10",
    "RN01", "RN02", "RN03",
    "SN01", "SN03"
]

PERCENTIL = 0.75

PERIODOS_VALIDOS = {
    "TODO",
    "36_MESES",
    "24_MESES"
}


# ============================================================
# 1. CONSULTAR HISTÓRICO
# ============================================================

def obtener_historico_modelo():

    query = text("""
        SELECT
            anp_codi,
            fecha,
            area_defo_total
        FROM public.datos_historicos
        WHERE anp_codi = ANY(:anps)
        ORDER BY fecha, anp_codi
    """)

    with engine.connect() as conn:
        df = pd.read_sql(
            query,
            conn,
            params={"anps": ANP_MODELO}
        )

    if df.empty:
        raise ValueError(
            "No se encontraron datos históricos para las ANP del modelo."
        )

    df["fecha"] = pd.to_datetime(
        df["fecha"],
        errors="raise"
    )

    df["mes_calendario"] = df["fecha"].dt.to_period("M")

    return df


# ============================================================
# 2. VALIDAR HISTÓRICO
# ============================================================

def validar_historico(df):

    anp_encontradas = set(df["anp_codi"].unique())
    anp_esperadas = set(ANP_MODELO)

    faltantes = anp_esperadas - anp_encontradas

    if faltantes:
        raise ValueError(
            f"Faltan ANP del modelo en el histórico: {sorted(faltantes)}"
        )

    if df["area_defo_total"].isna().any():
        raise ValueError(
            "Existen valores nulos en area_defo_total."
        )

    if (df["area_defo_total"] < 0).any():
        raise ValueError(
            "Existen valores negativos en area_defo_total."
        )

    if df.duplicated(
        ["anp_codi", "mes_calendario"]
    ).any():
        raise ValueError(
            "Existen registros duplicados para una misma ANP y mes."
        )


# ============================================================
# 3. DETERMINAR PERIODO
# ============================================================

def seleccionar_periodo(df, periodo):

    periodo = periodo.upper()

    if periodo not in PERIODOS_VALIDOS:
        raise ValueError(
            "Periodo inválido. Opciones: TODO, 36_MESES o 24_MESES."
        )

    fecha_final = df["mes_calendario"].max()

    if periodo == "TODO":
        fecha_inicial = df["mes_calendario"].min()

    elif periodo == "36_MESES":
        fecha_inicial = fecha_final - 35

    else:
        fecha_inicial = fecha_final - 23

    df_periodo = df[
        df["mes_calendario"].between(
            fecha_inicial,
            fecha_final
        )
    ].copy()

    return df_periodo, fecha_inicial, fecha_final


# ============================================================
# 4. VALIDAR COMPLETITUD DEL PERIODO
# ============================================================

def validar_completitud(df, fecha_inicial, fecha_final):

    meses_esperados = pd.period_range(
        start=fecha_inicial,
        end=fecha_final,
        freq="M"
    )

    cantidad_meses = len(meses_esperados)

    conteo = (
        df.groupby("anp_codi")["mes_calendario"]
        .nunique()
        .to_dict()
    )

    incompletas = {
        anp: conteo.get(anp, 0)
        for anp in ANP_MODELO
        if conteo.get(anp, 0) != cantidad_meses
    }

    if incompletas:
        raise ValueError(
            "El periodo seleccionado tiene meses faltantes. "
            f"Detalle: {incompletas}"
        )

    for anp in ANP_MODELO:

        meses_anp = set(
            df.loc[
                df["anp_codi"] == anp,
                "mes_calendario"
            ]
        )

        if meses_anp != set(meses_esperados):
            raise ValueError(
                f"La ANP {anp} no contiene todos los meses esperados."
            )


# ============================================================
# 5. CALCULAR UMBRALES P75
# ============================================================

def calcular_umbrales(periodo):

    periodo = periodo.upper()

    df = obtener_historico_modelo()

    validar_historico(df)

    (
        df_periodo,
        fecha_inicial,
        fecha_final
    ) = seleccionar_periodo(df, periodo)

    validar_completitud(
        df_periodo,
        fecha_inicial,
        fecha_final
    )

    df_periodo["mes"] = df_periodo["fecha"].dt.month

    umbrales = (
        df_periodo
        .groupby(["anp_codi", "mes"])["area_defo_total"]
        .agg(
            umbral_p75_ha=lambda x: x.quantile(PERCENTIL),
            n_observaciones="count"
        )
        .reset_index()
    )

    if len(umbrales) != 240:
        raise ValueError(
            f"Se esperaban 240 umbrales y se obtuvieron {len(umbrales)}."
        )

    if umbrales.duplicated(["anp_codi", "mes"]).any():
        raise ValueError(
            "Existen umbrales duplicados para una ANP y mes."
        )

    if umbrales["umbral_p75_ha"].isna().any():
        raise ValueError(
            "Se generaron umbrales nulos."
        )

    return {
        "periodo": periodo,
        "fecha_inicio": fecha_inicial.start_time.date(),
        "fecha_fin": fecha_final.end_time.date(),
        "total_anp": len(ANP_MODELO),
        "total_umbrales": len(umbrales),
        "umbrales": umbrales
    }


# ============================================================
# 6. GUARDAR CONFIGURACIÓN Y UMBRALES EN SUPABASE
# ============================================================

def guardar_configuracion(resultado):

    df_umbrales = resultado["umbrales"]

    with engine.begin() as conn:

        query_config = text("""
            INSERT INTO public.configuraciones_umbrales_f1 (
                metodo,
                periodo_seleccionado,
                fecha_inicio,
                fecha_fin,
                percentil,
                estado
            )
            VALUES (
                :metodo,
                :periodo,
                :fecha_inicio,
                :fecha_fin,
                :percentil,
                'HISTORICO'
            )
            RETURNING id
        """)

        configuracion_id = conn.execute(
            query_config,
            {
                "metodo": "P75 por ANP y mes calendario",
                "periodo": resultado["periodo"],
                "fecha_inicio": resultado["fecha_inicio"],
                "fecha_fin": resultado["fecha_fin"],
                "percentil": 75
            }
        ).scalar_one()

        registros = [
            {
                "configuracion_id": configuracion_id,
                "anp_codi": row.anp_codi,
                "mes": int(row.mes),
                "umbral_p75_ha": float(row.umbral_p75_ha),
                "n_observaciones": int(row.n_observaciones)
            }
            for row in df_umbrales.itertuples(index=False)
        ]

        query_umbrales = text("""
            INSERT INTO public.umbrales_f1 (
                configuracion_id,
                anp_codi,
                mes,
                umbral_p75_ha,
                n_observaciones
            )
            VALUES (
                :configuracion_id,
                :anp_codi,
                :mes,
                :umbral_p75_ha,
                :n_observaciones
            )
        """)

        conn.execute(
            query_umbrales,
            registros
        )

    return {
        "configuracion_id": configuracion_id,
        "registros_guardados": len(registros),
        "estado": "HISTORICO"
    }
def activar_configuracion(configuracion_id: int):
    """
    Activa una configuración de umbrales F1.

    La configuración activa anterior pasa a HISTORICO.
    Los cambios se realizan en una única transacción.
    """

    with engine.begin() as conn:

        # 1. Verificar que la configuración exista
        configuracion = conn.execute(
            text("""
                SELECT id, estado
                FROM configuraciones_umbrales_f1
                WHERE id = :configuracion_id
                FOR UPDATE
            """),
            {"configuracion_id": configuracion_id}
        ).mappings().first()

        if configuracion is None:
            raise ValueError(
                f"No existe la configuración {configuracion_id}."
            )

        # 2. Verificar que tenga los 240 umbrales
        total_umbrales = conn.execute(
            text("""
                SELECT COUNT(*)
                FROM umbrales_f1
                WHERE configuracion_id = :configuracion_id
            """),
            {"configuracion_id": configuracion_id}
        ).scalar_one()

        if total_umbrales != 240:
            raise ValueError(
                f"La configuración debe tener 240 umbrales. "
                f"Actualmente tiene {total_umbrales}."
            )

        # 3. Verificar que incluya las 20 ANP esperadas
        total_anp = conn.execute(
            text("""
                SELECT COUNT(DISTINCT anp_codi)
                FROM umbrales_f1
                WHERE configuracion_id = :configuracion_id
            """),
            {"configuracion_id": configuracion_id}
        ).scalar_one()

        if total_anp != 20:
            raise ValueError(
                f"La configuración debe incluir 20 ANP. "
                f"Actualmente incluye {total_anp}."
            )

        # 4. Desactivar la configuración activa anterior
        conn.execute(
            text("""
                UPDATE configuraciones_umbrales_f1
                SET estado = 'HISTORICO'
                WHERE estado = 'ACTIVO'
            """)
        )

        # 5. Activar la configuración seleccionada
        conn.execute(
            text("""
                UPDATE configuraciones_umbrales_f1
                SET estado = 'ACTIVO'
                WHERE id = :configuracion_id
            """),
            {"configuracion_id": configuracion_id}
        )

    return {
        "configuracion_id": configuracion_id,
        "estado": "ACTIVO",
        "total_umbrales": total_umbrales,
        "total_anp": total_anp
    }