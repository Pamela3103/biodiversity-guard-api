
import pandas as pd
from sqlalchemy import text

from main import engine


def obtener_historico_modelos():
    """
    Recupera el historial de las 20 ANP utilizadas
    por los modelos finales.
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

    return df


def construir_features_frente1(df):
    """
    Construye las características necesarias para F1
    utilizando el historial mensual de cada ANP.
    """

    df = df.copy()
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df.sort_values(["anp_codi", "fecha"])

    # Sumar minería y tala ilegal
    df["ILEGAL_HA"] = (
        df["mineria_ilegal_ha"] + df["tala_ilegal_ha"]
    )

    # Características temporales por ANP
    grupos = df.groupby("anp_codi")

    df["AREA_MES_ANTERIOR"] = grupos[
        "area_defo_total"
    ].shift(1)

    df["AREA_PROM_3M"] = grupos[
        "area_defo_total"
    ].transform(
        lambda serie: serie.rolling(
            window=3,
            min_periods=3
        ).mean()
    )

    # Temporada seca: mayo a octubre
    df["SECA_MES_ACTUAL"] = (
        df["fecha"].dt.month.between(5, 10).astype(int)
    )

    df["SECA_MES_SIGUIENTE"] = (
        (df["fecha"].dt.month % 12 + 1).between(5, 10).astype(int)
    )

    return df


def obtener_features_frente1(fecha):
    """
    Obtiene las características de las 20 ANP
    para ejecutar el modelo F1 en una fecha determinada.
    """

    df = obtener_historico_modelos()
    df = construir_features_frente1(df)

    fecha = pd.to_datetime(fecha)

    # Seleccionar el mes que se utilizará para predecir
    datos = df[df["fecha"] == fecha].copy()

    # Adaptar los nombres al formato del modelo
    datos = datos.rename(columns={
        "area_defo_total": "AREA_DEFO_TOTAL",
        "num_eventos": "NUM_EVENTOS",
        "temp_media": "TEMP_MEDIA",
        "hr_media": "HR_MEDIA",
        "precipitacion_mensual": "PRECIPITACION_MENSUAL",
        "distancia_vias_acceso_km": "DISTANCIA_VIAS_ACCESO_KM",
        "poblacion_cercana": "POBLACION_CERCANA",
        "cobertura_bosque_ha": "COBERTURA_BOSQUE_HA",
        "categoria": "CATEGORIA"
    })

    return datos


def obtener_features_frente2(fecha):
    """
    Obtiene las características necesarias para F2
    desde la tabla datos_frente2.
    """

    query = """
        SELECT
            f2.anp_codi,
            f2.fecha,
            f2.area_mes_anterior,
            f2.ilegal_ha,
            f2.num_eventos,
            f2.temp_media,
            f2.hr_media,
            f2.precipitacion_mensual,
            f2.seca_mes_actual,
            f2.poblacion_cercana,
            f2.cobertura_bosque_ha,
            f2.categoria
        FROM datos_frente2 f2
        WHERE f2.fecha = :fecha
          AND f2.anp_codi IN (
              SELECT DISTINCT anp_codi
              FROM predicciones_frente2
              WHERE modelo_utilizado = 'CatBoostClassifier_Final'
          )
        ORDER BY f2.anp_codi;
    """

    with engine.connect() as conn:
        df = pd.read_sql(
            text(query),
            conn,
            params={"fecha": fecha}
        )

    # Adaptar nombres al formato esperado por el modelo
    df = df.rename(columns={
        "area_mes_anterior": "AREA_MES_ANTERIOR",
        "ilegal_ha": "ILEGAL_HA",
        "num_eventos": "NUM_EVENTOS",
        "temp_media": "TEMP_MEDIA",
        "hr_media": "HR_MEDIA",
        "precipitacion_mensual": "PRECIPITACION_MENSUAL",
        "seca_mes_actual": "SECA_MES_ACTUAL",
        "poblacion_cercana": "POBLACION_CERCANA",
        "cobertura_bosque_ha": "COBERTURA_BOSQUE_HA",
        "categoria": "CATEGORIA"
    })

    return df
