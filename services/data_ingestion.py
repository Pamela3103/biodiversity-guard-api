import uuid
import pandas as pd
from sqlalchemy import text

from services.database import engine


# ============================================================
# CONFIGURACIÓN
# ============================================================

ANP_MODELO = {
    "BP01", "BP02", "BP04",
    "PN01", "PN02", "PN04", "PN05", "PN10",
    "RC01", "RC02", "RC05", "RC06", "RC07", "RC08", "RC10",
    "RN01", "RN02", "RN03",
    "SN01", "SN03"
}

COLUMNAS_OBLIGATORIAS = [
    "anp_codi",
    "fecha",
    "area_defo_total",
    "num_eventos",
    "agricultura_ha",
    "infraestructura_ha",
    "mineria_ilegal_ha",
    "tala_ilegal_ha",
    "temp_media",
    "hr_media",
    "precipitacion_mensual",
    "poblacion_cercana",
    "cobertura_bosque_ha",
    "distancia_vias_acceso_km",
]

COLUMNAS_OPCIONALES = [
    "causa_predominante",
    "pct_bosque_restante",
    "densidad_poblacional_hab_km2",
    "distancia_centro_poblado_km",
]

COLUMNAS_NUMERICAS = [
    "area_defo_total",
    "num_eventos",
    "agricultura_ha",
    "infraestructura_ha",
    "mineria_ilegal_ha",
    "tala_ilegal_ha",
    "temp_media",
    "hr_media",
    "precipitacion_mensual",
    "poblacion_cercana",
    "cobertura_bosque_ha",
    "distancia_vias_acceso_km",
    "pct_bosque_restante",
    "densidad_poblacional_hab_km2",
    "distancia_centro_poblado_km",
]

COLUMNAS_NO_NEGATIVAS = [
    "area_defo_total",
    "agricultura_ha",
    "infraestructura_ha",
    "mineria_ilegal_ha",
    "tala_ilegal_ha",
    "precipitacion_mensual",
    "cobertura_bosque_ha",
    "distancia_vias_acceso_km",
    "densidad_poblacional_hab_km2",
    "distancia_centro_poblado_km",
]

COLUMNAS_ENTERAS = [
    "num_eventos",
    "poblacion_cercana",
]


# ============================================================
# 1. VALIDACIÓN Y NORMALIZACIÓN DEL CSV
# ============================================================

def validar_csv(df):
    """
    Valida y normaliza un archivo mensual.

    No modifica la base de datos.
    Retorna un DataFrame listo para su almacenamiento.
    """

    if df is None or df.empty:
        raise ValueError("El archivo CSV está vacío.")

    df = df.copy()

    # Normalizar nombres de columnas.
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
    )

    if df.columns.duplicated().any():
        raise ValueError(
            "El CSV contiene nombres de columnas duplicados."
        )

    faltantes = [
        col for col in COLUMNAS_OBLIGATORIAS
        if col not in df.columns
    ]

    if faltantes:
        raise ValueError(
            f"Faltan columnas obligatorias: {faltantes}"
        )

    permitidas = (
        set(COLUMNAS_OBLIGATORIAS)
        | set(COLUMNAS_OPCIONALES)
    )

    no_admitidas = [
        col for col in df.columns
        if col not in permitidas
    ]

    if no_admitidas:
        raise ValueError(
            f"Columnas no reconocidas: {no_admitidas}"
        )

    # Normalizar códigos de ANP.
    df["anp_codi"] = (
        df["anp_codi"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    if df["anp_codi"].isna().any() or (
        df["anp_codi"] == ""
    ).any():
        raise ValueError(
            "Existen códigos de ANP vacíos."
        )

    # Validar duplicados dentro del archivo.
    if df["anp_codi"].duplicated().any():
        duplicados = (
            df.loc[
                df["anp_codi"].duplicated(keep=False),
                "anp_codi"
            ].tolist()
        )

        raise ValueError(
            f"Existen ANP duplicadas: {duplicados}"
        )

    # Validar que estén las 20 ANP esperadas.
    anps_recibidas = set(df["anp_codi"])

    faltantes_anp = ANP_MODELO - anps_recibidas
    adicionales_anp = anps_recibidas - ANP_MODELO

    if faltantes_anp or adicionales_anp:
        raise ValueError(
            "El archivo debe contener exactamente las 20 ANP "
            "del modelo. "
            f"Faltantes: {sorted(faltantes_anp)}. "
            f"No reconocidas: {sorted(adicionales_anp)}."
        )

    # Validar fechas.
    df["fecha"] = pd.to_datetime(
        df["fecha"],
        errors="coerce"
    )

    if df["fecha"].isna().any():
        raise ValueError(
            "Existen fechas vacías o inválidas."
        )

    fechas = df["fecha"].dt.to_period("M").unique()

    if len(fechas) != 1:
        raise ValueError(
            "El CSV debe contener información de un único mes."
        )

    if not df["fecha"].dt.is_month_start.all():
        raise ValueError(
            "Las fechas deben corresponder al primer día del mes."
        )

    fecha_mes = df["fecha"].iloc[0]

    if not (df["fecha"] == fecha_mes).all():
        raise ValueError(
            "Todas las ANP deben tener la misma fecha."
        )

    # Validar variables numéricas obligatorias y opcionales.
    for col in COLUMNAS_NUMERICAS:

        if col not in df.columns:
            continue

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    for col in COLUMNAS_OBLIGATORIAS:
        if col == "anp_codi" or col == "fecha":
            continue

        if df[col].isna().any():
            raise ValueError(
                f"La columna obligatoria '{col}' "
                "contiene valores vacíos o inválidos."
            )

    # Los valores opcionales vacíos se conservan como NULL.
    # Los textos numéricos inválidos también se consideran error.
    for col in COLUMNAS_OPCIONALES:
        if col not in df.columns:
            continue

        valores_originales = df[col].copy()
        valores_convertidos = pd.to_numeric(
            valores_originales,
            errors="coerce"
        ) if col in COLUMNAS_NUMERICAS else valores_originales

        if col in COLUMNAS_NUMERICAS:
            invalidos = (
                valores_originales.notna()
                & valores_convertidos.isna()
            )

            if invalidos.any():
                raise ValueError(
                    f"La columna opcional '{col}' "
                    "contiene valores numéricos inválidos."
                )

            df[col] = valores_convertidos

    # Validar valores no negativos.
    for col in COLUMNAS_NO_NEGATIVAS:
        if col in df.columns:
            if (df[col].dropna() < 0).any():
                raise ValueError(
                    f"La columna '{col}' no puede contener "
                    "valores negativos."
                )

    # Validar porcentajes.
    if "pct_bosque_restante" in df.columns:
        valores = df["pct_bosque_restante"].dropna()

        if not valores.between(0, 100).all():
            raise ValueError(
                "pct_bosque_restante debe estar entre 0 y 100."
            )

    # Validar humedad.
    if not df["hr_media"].between(0, 100).all():
        raise ValueError(
            "hr_media debe estar entre 0 y 100."
        )

    # Validar variables enteras.
    for col in COLUMNAS_ENTERAS:
        if not (df[col] % 1 == 0).all():
            raise ValueError(
                f"La columna '{col}' debe contener enteros."
            )

    # Derivar año y mes de reporte.
    df["anio_reporte"] = df["fecha"].dt.year
    df["mes_imag"] = df["fecha"].dt.month

    # Ordenar registros.
    df = df.sort_values(
        "anp_codi"
    ).reset_index(drop=True)

    return df

def validar_periodo_siguiente(fecha, conn=None):
    """
    Verifica que el periodo recibido sea el siguiente
    al último mes registrado en datos_historicos.

    Si todavía no existen datos históricos, permite
    la primera carga.
    """

    fecha_recibida = (
        pd.Timestamp(fecha)
        .to_period("M")
        .to_timestamp()
        .date()
    )

    query = text("""
        SELECT MAX(fecha)
        FROM public.datos_historicos
    """)

    if conn is not None:
        ultimo_periodo = conn.execute(query).scalar()
    else:
        with engine.connect() as conexion:
            ultimo_periodo = conexion.execute(query).scalar()

    # Permitir la primera carga si el histórico está vacío.
    if ultimo_periodo is None:
        return

    ultimo_periodo = pd.Timestamp(ultimo_periodo)

    siguiente_periodo = (
        ultimo_periodo.to_period("M") + 1
    ).to_timestamp().date()

    if fecha_recibida != siguiente_periodo:
        raise ValueError(
            "El periodo del archivo no es válido. "
            f"El último periodo registrado es "
            f"{ultimo_periodo.strftime('%m/%Y')}. "
            f"Solo se permite cargar "
            f"{siguiente_periodo.strftime('%m/%Y')}."
        )

# ============================================================
# 2. CONSTRUCCIÓN DEL NIVEL DE RIESGO REAL
# ============================================================

def calcular_nivel_riesgo(df):
    """
    Reproduce las reglas de umbrales documentadas
    para construir la etiqueta NIVEL_RIESGO.

    Respeta el orden de prioridad de las reglas.
    """

    df = df.copy()

    ilegal = (
        df["mineria_ilegal_ha"]
        + df["tala_ilegal_ha"]
    )

    agricultura_infraestructura = (
        df["agricultura_ha"]
        + df["infraestructura_ha"]
    )

    area_total = df["area_defo_total"]
    distancia = df["distancia_vias_acceso_km"]

    condiciones = [
        (
            (ilegal > 5)
            & (
                (area_total > 10)
                | (distancia < 10)
                | (agricultura_infraestructura > 2)
            )
        ),

        (ilegal > 2),

        (
            (area_total > 5)
            & (distancia < 15)
        ),

        (
            (ilegal == 0)
            & (area_total <= 1.5)
        ),
    ]

    niveles = [
        "CRÍTICO",
        "ALTO",
        "ALTO",
        "BAJO",
    ]

    df["nivel_riesgo"] = pd.Series(
        "MODERADO",
        index=df.index,
        dtype="object"
    )

    for condicion, nivel in zip(condiciones, niveles):
        df.loc[condicion, "nivel_riesgo"] = nivel

    return df


# ============================================================
# 3. VALIDAR QUE LAS ANP EXISTAN EN EL CATÁLOGO
# ============================================================

def validar_catalogo_anp(df):
    """
    Comprueba que los códigos del archivo existan
    en la tabla anp de Supabase.
    """

    with engine.connect() as conn:
        registros = conn.execute(
            text("""
                SELECT anp_codi
                FROM anp
                WHERE anp_codi = ANY(:anps)
            """),
            {"anps": df["anp_codi"].tolist()}
        ).scalars().all()

    anps_bd = set(registros)
    anps_archivo = set(df["anp_codi"])

    if anps_bd != anps_archivo:
        raise ValueError(
            "Los códigos del CSV no coinciden con "
            "el catálogo de ANP de la base de datos."
        )


# ============================================================
# 4. INSERTAR OBSERVACIONES EN EL HISTÓRICO
# ============================================================
def insertar_historico(df, nombre_archivo, es_prueba=False):
    """
    Registra una carga y sus 20 observaciones históricas.

    Ambas inserciones se realizan en una sola transacción.
    No elimina ni sobrescribe información anterior.
    """

    df = df.copy()

    columnas_insertar = [
        "anp_codi",
        "fecha",
        "anio_reporte",
        "mes_imag",
        "area_defo_total",
        "num_eventos",
        "causa_predominante",
        "agricultura_ha",
        "infraestructura_ha",
        "mineria_ilegal_ha",
        "tala_ilegal_ha",
        "temp_media",
        "hr_media",
        "precipitacion_mensual",
        "cobertura_bosque_ha",
        "pct_bosque_restante",
        "poblacion_cercana",
        "densidad_poblacional_hab_km2",
        "distancia_vias_acceso_km",
        "distancia_centro_poblado_km",
        "nivel_riesgo",
    ]

    # Completar columnas opcionales ausentes con NULL.
    for col in columnas_insertar:
        if col not in df.columns:
            df[col] = None

    fecha = pd.Timestamp(df["fecha"].iloc[0]).date()
    carga_id = uuid.uuid4()

    registros = (
        df[columnas_insertar]
        .astype(object)
        .where(pd.notna(df[columnas_insertar]), None)
        .to_dict(orient="records")
    )

    # Asociar cada observación con su carga.
    for registro in registros:
        registro["carga_id"] = carga_id

    with engine.begin() as conn:
        # 1. Validar continuidad mensual.
        validar_periodo_siguiente(fecha, conn=conn)

        # 2. Comprobar que no existan registros para ese mes.
        existentes = conn.execute(
            text("""
                SELECT anp_codi
                FROM datos_historicos
                WHERE fecha = :fecha
                  AND anp_codi = ANY(:anps)
            """),
            {
                "fecha": fecha,
                "anps": df["anp_codi"].tolist()
            }
        ).scalars().all()

        if existentes:
            raise ValueError(
                "Ya existen registros para este mes. "
                "No se sobrescribirá el histórico. "
                f"ANP encontradas: {sorted(existentes)}."
            )

        # 2. Registrar la carga.
        conn.execute(
            text("""
                INSERT INTO cargas_datos (
                    id,
                    nombre_archivo,
                    fecha_periodo,
                    es_prueba,
                    estado,
                    cantidad_registros
                )
                VALUES (
                    :id,
                    :nombre_archivo,
                    :fecha_periodo,
                    :es_prueba,
                    'CARGADO',
                    :cantidad_registros
                )
            """),
            {
                "id": carga_id,
                "nombre_archivo": nombre_archivo,
                "fecha_periodo": fecha,
                "es_prueba": es_prueba,
                "cantidad_registros": len(registros)
            }
        )

        # 3. Insertar las observaciones históricas.
        conn.execute(
            text("""
                INSERT INTO datos_historicos (
                    anp_codi,
                    fecha,
                    anio_reporte,
                    mes_imag,
                    area_defo_total,
                    num_eventos,
                    causa_predominante,
                    agricultura_ha,
                    infraestructura_ha,
                    mineria_ilegal_ha,
                    tala_ilegal_ha,
                    temp_media,
                    hr_media,
                    precipitacion_mensual,
                    cobertura_bosque_ha,
                    pct_bosque_restante,
                    poblacion_cercana,
                    densidad_poblacional_hab_km2,
                    distancia_vias_acceso_km,
                    distancia_centro_poblado_km,
                    nivel_riesgo,
                    carga_id
                )
                VALUES (
                    :anp_codi,
                    :fecha,
                    :anio_reporte,
                    :mes_imag,
                    :area_defo_total,
                    :num_eventos,
                    :causa_predominante,
                    :agricultura_ha,
                    :infraestructura_ha,
                    :mineria_ilegal_ha,
                    :tala_ilegal_ha,
                    :temp_media,
                    :hr_media,
                    :precipitacion_mensual,
                    :cobertura_bosque_ha,
                    :pct_bosque_restante,
                    :poblacion_cercana,
                    :densidad_poblacional_hab_km2,
                    :distancia_vias_acceso_km,
                    :distancia_centro_poblado_km,
                    :nivel_riesgo,
                    :carga_id
                )
            """),
            registros
        )

    return {
        "carga_id": str(carga_id),
        "registros_insertados": len(registros),
        "fecha": str(fecha),
        "anps": int(df["anp_codi"].nunique()),
        "es_prueba": es_prueba
    }


# ============================================================
# 5. PROCESO PRINCIPAL DE CARGA
# ============================================================
def procesar_carga_csv(
    df,
    modo_prueba=False,
    nombre_archivo=None,
    es_prueba=False
):
    """
    Valida un CSV mensual, calcula el nivel de riesgo
    y permite validar o almacenar los registros en Supabase.

    modo_prueba=True:
        Solo valida. No guarda información.

    es_prueba=True:
        Guarda información identificada como carga de prueba.
    """

    # 1. Validar estructura y contenido.
    datos = validar_csv(df)

    # 2. Validar que sea el siguiente periodo mensual.
    validar_periodo_siguiente(datos["fecha"].iloc[0])

    # 3. Verificar que los códigos existan en el catálogo.
    validar_catalogo_anp(datos)

    # 3. Calcular el nivel de riesgo real.
    datos = calcular_nivel_riesgo(datos)

    # 4. Preparar resumen.
    fecha = datos["fecha"].iloc[0]

    distribucion_riesgo = (
        datos["nivel_riesgo"]
        .value_counts()
        .to_dict()
    )

    resumen = {
        "filas": len(datos),
        "anp_unicas": int(datos["anp_codi"].nunique()),
        "fecha": str(pd.Timestamp(fecha).date()),
        "distribucion_riesgo": distribucion_riesgo,
        "riesgo_real": datos[
            ["anp_codi", "nivel_riesgo"]
        ].to_dict(orient="records")
    }

    # 5. Modo de prueba: validar sin insertar.
    if modo_prueba:
        return {
            "estado": "validado",
            "modo": "prueba",
            "mensaje": (
                "CSV validado correctamente. "
                "No se insertaron registros en Supabase."
            ),
            **resumen
        }

    # 6. Para guardar, necesitamos el nombre del archivo.
    if not nombre_archivo:
        raise ValueError(
            "Debes proporcionar el nombre del archivo CSV."
        )

    # 7. Modo de carga: registrar carga y observaciones.
    resultado = insertar_historico(
        datos,
        nombre_archivo=nombre_archivo,
        es_prueba=es_prueba
    )

    return {
        "estado": "correcto",
        "modo": "carga",
        "mensaje": "Datos históricos insertados correctamente.",
        "resultado": resultado,
        **resumen
    }