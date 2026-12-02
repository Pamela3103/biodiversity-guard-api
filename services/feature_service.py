
import pandas as pd
from sqlalchemy import text

from services.database import engine


# ============================================================
# CONFIGURACIÓN DE VARIABLES
# ============================================================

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


# ============================================================
# 1. OBTENER HISTÓRICO DE LAS 20 ANP DEL MODELO
# ============================================================

def obtener_historico_modelos():
    """
    Recupera los datos históricos de las 20 ANP utilizadas
    por los modelos finales.

    La tabla datos_historicos es la fuente de observaciones reales.
    La categoría se obtiene del catálogo de ANP.
    """

    query = """
        SELECT
            dh.anp_codi,
            dh.fecha,
            dh.area_defo_total,
            dh.num_eventos,
            dh.mineria_ilegal_ha,
            dh.tala_ilegal_ha,
            dh.temp_media,
            dh.hr_media,
            dh.precipitacion_mensual,
            dh.distancia_vias_acceso_km,
            dh.poblacion_cercana,
            dh.cobertura_bosque_ha,
            a.categoria
        FROM datos_historicos dh
        INNER JOIN anp a
            ON dh.anp_codi = a.anp_codi
        WHERE dh.anp_codi IN (
            SELECT DISTINCT anp_codi
            FROM predicciones_frente1
            WHERE modelo_utilizado = 'RandomForestRegressor_Final'
        )
        ORDER BY dh.anp_codi, dh.fecha;
    """

    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn)

    if df.empty:
        raise ValueError(
            "No se encontraron datos históricos para las ANP del modelo."
        )

    df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")

    if df["fecha"].isna().any():
        raise ValueError(
            "El histórico contiene fechas inválidas."
        )

    # Normalizar las fechas al primer día de cada mes.
    df["fecha"] = (
        df["fecha"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    # Evitar cálculos temporales sobre registros duplicados.
    if df.duplicated(subset=["anp_codi", "fecha"]).any():
        raise ValueError(
            "Existen registros históricos duplicados "
            "para una misma ANP y mes."
        )

    return df


# ============================================================
# 2. CONSTRUCCIÓN DE CARACTERÍSTICAS TEMPORALES
# ============================================================

def construir_features_temporales(df):
    """
    Construye las características temporales compartidas
    por los modelos F1 y F2.

    Reproduce la lógica utilizada en el Colab:
    - AREA_MES_ANTERIOR: mes inmediatamente anterior.
    - ILEGAL_HA: minería ilegal + tala ilegal.
    - SECA_MES_ACTUAL: mayo a octubre.
    """

    df = df.copy()

    df["fecha"] = pd.to_datetime(df["fecha"])

    df = df.sort_values(
        ["anp_codi", "fecha"]
    ).reset_index(drop=True)

    grupos = df.groupby("anp_codi", sort=False)

    # --------------------------------------------------------
    # Mes absoluto para verificar continuidad temporal
    # --------------------------------------------------------

    df["_MES_ABSOLUTO"] = (
        df["fecha"].dt.year * 12
        + df["fecha"].dt.month
    )

    mes_anterior = grupos["_MES_ABSOLUTO"].shift(1)

    consecutivo_anterior = (
        df["_MES_ABSOLUTO"] - mes_anterior
    ).eq(1)

    # --------------------------------------------------------
    # 1. Deforestación del mes anterior
    # --------------------------------------------------------

    area_anterior = grupos["area_defo_total"].shift(1)

    df["AREA_MES_ANTERIOR"] = (
        area_anterior.where(consecutivo_anterior)
    )

    # --------------------------------------------------------
    # 2. Hectáreas de actividades ilegales
    # --------------------------------------------------------

    df["ILEGAL_HA"] = df[
        ["mineria_ilegal_ha", "tala_ilegal_ha"]
    ].sum(axis=1, min_count=2)

    # --------------------------------------------------------
    # 3. Promedio de deforestación de tres meses
    #    Solo cuando los tres meses son consecutivos.
    # --------------------------------------------------------

    mes_dos_antes = grupos["_MES_ABSOLUTO"].shift(2)

    area_dos_antes = grupos["area_defo_total"].shift(2)

    tres_meses_consecutivos = (
        consecutivo_anterior
        & (
            df["_MES_ABSOLUTO"] - mes_dos_antes
        ).eq(2)
    )

    df["AREA_PROM_3M"] = (
        (
            df["area_defo_total"]
            + area_anterior
            + area_dos_antes
        ) / 3
    ).where(tres_meses_consecutivos)

    # --------------------------------------------------------
    # 4. Temporada seca
    # --------------------------------------------------------

    mes_actual = df["fecha"].dt.month

    mes_siguiente = (mes_actual % 12) + 1

    df["SECA_MES_ACTUAL"] = (
        mes_actual.between(5, 10).astype(int)
    )

    df["SECA_MES_SIGUIENTE"] = (
        mes_siguiente.between(5, 10).astype(int)
    )

    return df


# ============================================================
# 3. PREPARAR CARACTERÍSTICAS DEL FRENTE 1
# ============================================================

def construir_features_frente1(df):
    """
    Prepara las 14 variables predictoras de Random Forest.
    """

    df = construir_features_temporales(df)

    datos = df.rename(columns={
        "area_defo_total": "AREA_DEFO_TOTAL",
        "num_eventos": "NUM_EVENTOS",
        "temp_media": "TEMP_MEDIA",
        "hr_media": "HR_MEDIA",
        "precipitacion_mensual": "PRECIPITACION_MENSUAL",
        "distancia_vias_acceso_km": "DISTANCIA_VIAS_ACCESO_KM",
        "poblacion_cercana": "POBLACION_CERCANA",
        "cobertura_bosque_ha": "COBERTURA_BOSQUE_HA",
        "categoria": "CATEGORIA",
    })

    columnas = (
        ["anp_codi", "fecha"]
        + PREDICTORAS_F1
    )

    return datos[columnas].copy()


def obtener_features_frente1(fecha):
    """
    Obtiene las características de las 20 ANP para F1
    en el mes indicado.
    """

    df = obtener_historico_modelos()

    datos = construir_features_frente1(df)

    fecha = (
        pd.Timestamp(fecha)
        .to_period("M")
        .to_timestamp()
    )

    datos = datos[datos["fecha"] == fecha].copy()

    return datos.sort_values("anp_codi").reset_index(drop=True)


# ============================================================
# 4. PREPARAR CARACTERÍSTICAS DEL FRENTE 2
# ============================================================

def construir_features_frente2(df):
    """
    Prepara las 10 variables predictoras de CatBoost.

    No utiliza NIVEL_RIESGO como predictor.
    El nivel de riesgo será generado por el modelo.
    """

    df = construir_features_temporales(df)

    datos = df.rename(columns={
        "num_eventos": "NUM_EVENTOS",
        "temp_media": "TEMP_MEDIA",
        "hr_media": "HR_MEDIA",
        "precipitacion_mensual": "PRECIPITACION_MENSUAL",
        "poblacion_cercana": "POBLACION_CERCANA",
        "cobertura_bosque_ha": "COBERTURA_BOSQUE_HA",
        "categoria": "CATEGORIA",
    })

    columnas = (
        ["anp_codi", "fecha"]
        + PREDICTORAS_F2
    )

    return datos[columnas].copy()


def obtener_features_frente2(fecha):
    """
    Obtiene las características de las 20 ANP para F2
    en el mes indicado, directamente desde datos_historicos.
    """

    df = obtener_historico_modelos()

    datos = construir_features_frente2(df)

    fecha = (
        pd.Timestamp(fecha)
        .to_period("M")
        .to_timestamp()
    )

    datos = datos[datos["fecha"] == fecha].copy()

    return datos.sort_values("anp_codi").reset_index(drop=True)
