"""Construcción de oportunidades y de variables observables antes de la alerta."""

import pandas as pd


CLAVES = ["visitorid", "itemid"]


def altas_por_compra(altas, compras):
    """Conserva la primera adición del par y la primera después de cada compra observada."""
    compras_previas = compras[CLAVES + ["compra"]].rename(columns={"compra": "compra_anterior"})
    intentos = pd.merge_asof(
        altas, compras_previas, by=CLAVES, left_on="alta", right_on="compra_anterior",
        direction="backward", allow_exact_matches=False,
    )
    return intentos.drop_duplicates(CLAVES + ["compra_anterior"]).copy()


def construir_oportunidades(eventos, silencio, ventana_compra):
    """Aplica las dos reglas al registro ordenado y devuelve los conteos de elegibilidad."""
    if not pd.Timedelta(0) < silencio < ventana_compra:
        raise ValueError("El silencio debe ser positivo y terminar antes del horizonte de compra.")

    altas_desarrollo = eventos.loc[eventos["event"].eq("addtocart"), CLAVES + ["momento"]]
    compras = eventos.loc[eventos["event"].eq("transaction"), CLAVES + ["momento"]]
    compras = compras.rename(columns={"momento": "compra"})
    altas = altas_por_compra(altas_desarrollo.rename(columns={"momento": "alta"}), compras)
    cantidad_intentos = len(altas)
    altas["intento_adicional"] = altas.duplicated(CLAVES)
    altas = altas.loc[altas["alta"].add(ventana_compra).le(eventos["momento"].max())].copy()
    oportunidades = pd.merge_asof(
        altas, compras, by=CLAVES, left_on="alta", right_on="compra", direction="forward"
    )

    actividad = eventos[["visitorid", "momento"]].drop_duplicates().copy()
    siguiente = actividad.groupby("visitorid", sort=False)["momento"].shift(-1)
    inicio_silencio = siguiente.isna() | siguiente.sub(actividad["momento"]).gt(silencio)
    silencios = actividad.loc[inicio_silencio].rename(columns={"momento": "inicio_silencio"})

    oportunidades = pd.merge_asof(
        oportunidades,
        silencios,
        by="visitorid",
        left_on="alta",
        right_on="inicio_silencio",
        direction="forward",
    )
    oportunidades["alerta"] = oportunidades["inicio_silencio"] + silencio
    oportunidades["demora"] = oportunidades["alerta"] - oportunidades["alta"]
    oportunidades["compra_en_24h"] = oportunidades["compra"].le(
        oportunidades["alta"] + ventana_compra
    )

    sin_compra_previa = oportunidades["compra"].isna() | oportunidades["compra"].gt(
        oportunidades["alerta"]
    )
    silencio_original = oportunidades["demora"].eq(silencio)
    silencio_variante = oportunidades["demora"].lt(ventana_compra)
    original = silencio_original & sin_compra_previa
    variante = silencio_variante & sin_compra_previa

    assert not (original & ~variante).any()
    assert not oportunidades.duplicated(CLAVES + ["alta"]).any()
    assert not oportunidades.loc[variante].duplicated(CLAVES + ["alerta"]).any()
    assert not oportunidades.loc[variante & oportunidades["compra_en_24h"]].duplicated(CLAVES + ["compra"]).any()

    oportunidades["elegible_regla_original"] = original
    oportunidades["elegible_variante"] = variante

    filtros = pd.DataFrame({
        "etapa": [
            "Altas al carrito tras retirar duplicados exactos",
            "Primera adición de cada intento de compra",
            "Con 24 horas de seguimiento en desarrollo",
            "Cumple la regla de inactividad",
            "Elegible sin compra previa o simultánea a la alerta",
        ],
        "regla_original": [
            len(altas_desarrollo), cantidad_intentos, len(altas),
            silencio_original.sum(), original.sum(),
        ],
        "variante": [
            len(altas_desarrollo), cantidad_intentos, len(altas),
            silencio_variante.sum(), variante.sum(),
        ],
    }).set_index("etapa")
    descartes = -filtros.diff().astype("Int64")
    assert (descartes.iloc[1:] >= 0).all().all()
    return oportunidades, pd.concat({"filas": filtros, "descartadas_en_el_paso": descartes}, axis=1)


def _historial_al_corte(casos, historial, agrupacion, corte, incluir_simultaneos):
    cortes = casos.reset_index()[["indice_oportunidad", *agrupacion, corte]]
    coincidencias = pd.merge_asof(
        cortes.sort_values(corte),
        historial[[*agrupacion, "momento", "acumulado"]],
        by=agrupacion,
        left_on=corte,
        right_on="momento",
        direction="backward",
        allow_exact_matches=incluir_simultaneos,
    )
    return coincidencias.set_index("indice_oportunidad").reindex(casos.index)


def construir_variables(eventos, oportunidades):
    """Construye las entradas de cada oportunidad elegible usando el historial hasta su alerta."""
    columnas_base = CLAVES + [
        "alta",
        "inicio_silencio",
        "alerta",
        "compra_en_24h",
        "elegible_regla_original",
        "elegible_variante",
    ]
    tabla_oportunidades = oportunidades.loc[oportunidades["elegible_variante"], columnas_base].copy()
    tabla_oportunidades.index.name = "indice_oportunidad"

    vistas = eventos.loc[eventos["event"].eq("view"), CLAVES + ["momento"]].copy()
    vistas["acumulado"] = vistas.groupby(CLAVES, sort=False).cumcount() + 1
    vistas_previas = _historial_al_corte(tabla_oportunidades, vistas, CLAVES, "alta", False)
    vistas_al_alertar = _historial_al_corte(tabla_oportunidades, vistas, CLAVES, "alerta", True)
    vistas_al_alta = _historial_al_corte(tabla_oportunidades, vistas, CLAVES, "alta", True)

    compras_visitante = (
        eventos.loc[eventos["event"].eq("transaction"), ["visitorid", "momento", "transactionid"]]
        .drop_duplicates(["visitorid", "transactionid"])
        .copy()
    )
    compras_visitante["acumulado"] = compras_visitante.groupby("visitorid", sort=False).cumcount() + 1
    compras_previas = _historial_al_corte(
        tabla_oportunidades, compras_visitante, ["visitorid"], "alta", False
    )

    actividad_visitante = eventos[["visitorid", "momento"]].copy()
    actividad_visitante["acumulado"] = actividad_visitante.groupby("visitorid", sort=False).cumcount() + 1
    actividad_al_alta = _historial_al_corte(tabla_oportunidades, actividad_visitante, ["visitorid"], "alta", True)
    actividad_al_alertar = _historial_al_corte(tabla_oportunidades, actividad_visitante, ["visitorid"], "alerta", True)

    vistas["acumulado"] = vistas.groupby("visitorid", sort=False).cumcount() + 1
    vistas_totales_al_alta = _historial_al_corte(tabla_oportunidades, vistas, ["visitorid"], "alta", True)
    vistas_totales_al_alertar = _historial_al_corte(tabla_oportunidades, vistas, ["visitorid"], "alerta", True)

    tabla_oportunidades["vistas_previas_del_producto"] = vistas_previas["acumulado"].fillna(0).astype(int)
    tabla_oportunidades["compras_previas_del_visitante"] = compras_previas["acumulado"].fillna(0).astype(int)
    tabla_oportunidades["minutos_desde_ultima_vista_del_producto"] = (
        (tabla_oportunidades["alerta"] - vistas_al_alertar["momento"]).dt.total_seconds() / 60
    )
    tabla_oportunidades["interacciones_entre_alta_y_alerta"] = (
        actividad_al_alertar["acumulado"] - actividad_al_alta["acumulado"]
    ).astype(int)
    tabla_oportunidades["minutos_desde_alta_hasta_alerta"] = (
        (tabla_oportunidades["alerta"] - tabla_oportunidades["alta"]).dt.total_seconds() / 60
    )
    vistas_totales_desde_alta = vistas_totales_al_alertar["acumulado"].fillna(0) - vistas_totales_al_alta["acumulado"].fillna(0)
    vistas_mismo_producto_desde_alta = vistas_al_alertar["acumulado"].fillna(0) - vistas_al_alta["acumulado"].fillna(0)
    tabla_oportunidades["vistas_de_otros_productos_entre_alta_y_alerta"] = (
        vistas_totales_desde_alta - vistas_mismo_producto_desde_alta
    ).astype(int)

    for historial in (vistas_previas, compras_previas):
        conocido = historial["momento"].notna()
        assert historial.loc[conocido, "momento"].lt(tabla_oportunidades.loc[conocido, "alta"]).all()
    for historial in (vistas_al_alertar, actividad_al_alertar, vistas_totales_al_alertar):
        conocido = historial["momento"].notna()
        assert historial.loc[conocido, "momento"].le(tabla_oportunidades.loc[conocido, "alerta"]).all()
    assert tabla_oportunidades["vistas_de_otros_productos_entre_alta_y_alerta"].ge(0).all()
    assert tabla_oportunidades["vistas_de_otros_productos_entre_alta_y_alerta"].le(
        tabla_oportunidades["interacciones_entre_alta_y_alerta"]
    ).all()
    assert tabla_oportunidades.loc[
        tabla_oportunidades["elegible_regla_original"], "interacciones_entre_alta_y_alerta"
    ].eq(0).all()
    return tabla_oportunidades
