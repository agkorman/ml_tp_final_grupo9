"""Carga y auditoría del registro de eventos de Retailrocket."""

import pandas as pd


def cargar_eventos(ruta):
    """Lee el CSV y devuelve las fechas interpretadas y el diagnóstico por columna."""
    columnas = ["timestamp", "visitorid", "event", "itemid", "transactionid"]
    registros = pd.read_csv(ruta)
    if set(registros.columns) != set(columnas):
        raise ValueError(f"Columnas esperadas: {columnas}. Recibidas: {registros.columns.tolist()}")

    es_compra = registros["event"].eq("transaction")
    tipos_conocidos = registros["event"].isin(["view", "addtocart", "transaction"])
    timestamp = pd.to_numeric(registros["timestamp"], errors="coerce")
    momentos = pd.to_datetime(timestamp, unit="ms", utc=True, errors="coerce")
    errores = {
        "timestamp": momentos.isna() | timestamp.le(0) | timestamp.mod(1).ne(0),
        "event": ~tipos_conocidos,
    }
    for columna in ("visitorid", "itemid", "transactionid"):
        ids = pd.to_numeric(registros[columna], errors="coerce")
        obligatorios = es_compra if columna == "transactionid" else True
        errores[columna] = (
            (ids.isna() & obligatorios)
            | (ids.notna() & (ids.lt(0) | ids.mod(1).ne(0)))
            | (registros[columna].notna() & ids.isna())
        )
    errores["transactionid"] |= ~es_compra & registros["transactionid"].notna()

    calidad_columnas = pd.DataFrame({
        "tipo_leido": registros.dtypes.astype(str),
        "nulos": registros.isna().sum(),
        "incumplen_regla": {columna: errores[columna].sum() for columna in columnas},
    }).loc[columnas]
    calidad_columnas["regla"] = [
        "Milisegundos Unix positivos y convertibles",
        "Identificador entero no negativo, obligatorio",
        "Uno de los tres eventos documentados",
        "Identificador entero no negativo, obligatorio",
        "Identificador entero no negativo solo en compras",
    ]
    return registros, momentos, calidad_columnas


def preparar_eventos(registros, momentos, calidad_columnas):
    """Valida los registros, quita duplicados exactos y resume la limpieza."""
    if calidad_columnas["incumplen_regla"].gt(0).any():
        raise ValueError("Revisar los incumplimientos del esquema antes de construir oportunidades.")

    duplicado = registros.duplicated()
    eventos = registros.loc[~duplicado, ["visitorid", "event", "itemid", "transactionid"]].copy()
    eventos["momento"] = momentos.loc[eventos.index].dt.as_unit("ns")
    simultaneos = eventos.duplicated(["visitorid", "momento"], keep=False)
    eventos_por_tipo = pd.DataFrame({
        "filas_originales": registros["event"].value_counts(),
        "duplicados_exactos": registros.loc[duplicado, "event"].value_counts(),
        "filas_simultaneas_tras_deduplicar": eventos.loc[simultaneos, "event"].value_counts(),
        "filas_conservadas": eventos["event"].value_counts(),
    }).fillna(0).astype(int)

    return eventos, eventos_por_tipo.rename_axis("evento")


def separar_desarrollo(eventos, fin_desarrollo_utc, reserva_final):
    """Devuelve los eventos ordenados anteriores al inicio de la prueba."""
    fin_desarrollo = (
        pd.to_datetime(fin_desarrollo_utc, utc=True)
        if fin_desarrollo_utc is not None
        else eventos["momento"].max() - reserva_final
    )
    eventos = eventos.loc[eventos["momento"].lt(fin_desarrollo)].sort_values("momento")
    if eventos.empty:
        raise ValueError("El corte configurado no deja eventos de desarrollo.")
    return eventos, fin_desarrollo


def resumir_cobertura(eventos):
    """Resume la actividad por día completo y por visitante."""
    por_dia = eventos.resample("D", on="momento").size()
    dias_completos = por_dia.iloc[1:-1]  # Los días de los extremos pueden ser parciales.
    por_visitante = eventos.groupby("visitorid", sort=False).size()

    extremos = pd.DataFrame({
        "eventos_por_dia_completo": dias_completos.quantile([0, .5, .95, .99, 1]),
        "eventos_por_visitante": por_visitante.quantile([0, .5, .95, .99, 1]),
    })
    extremos = extremos.rename(index={0: "Mínimo", .5: "Mediana", .95: "P95", .99: "P99", 1: "Máximo"})
    return extremos, int(dias_completos.eq(0).sum())
