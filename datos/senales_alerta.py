"""Historial observable en el instante de decidir sobre un cupón."""

import numpy as np
import pandas as pd


def senales_al_alertar(eventos, casos, ventana):
    filas = casos.sort_values("alerta").reset_index()
    clave = casos.index.name
    resultado = pd.DataFrame(index=casos.index)

    def observar(historial, por, columnas):
        cruce = pd.merge_asof(
            filas[[clave, por, "alerta"]], historial[[por, "momento", *columnas]],
            by=por, left_on="alerta", right_on="momento", direction="backward",
        ).set_index(clave).reindex(casos.index)
        return cruce[columnas]

    # Los 30 minutos separan visitas. La alerta tiene su propio tiempo de espera.
    actividad = eventos[["visitorid", "itemid", "event", "momento"]].copy()
    actividad["es_alta"] = actividad.event.eq("addtocart")
    por_visitante = actividad.groupby("visitorid", sort=False)
    pausa = por_visitante.momento.diff().gt(pd.Timedelta(minutes=30))
    actividad["visita"] = pausa.groupby(actividad.visitorid, sort=False).cumsum()
    claves = ["visitorid", "visita"]
    visita = actividad.groupby(claves, sort=False)
    actividad["eventos_visita"] = visita.cumcount() + 1
    actividad["primer_evento_del_producto"] = ~actividad.duplicated(claves + ["itemid"])
    actividad["productos_visita"] = visita.primer_evento_del_producto.cumsum()
    actividad["altas_visita"] = visita.es_alta.cumsum()
    actividad["minutos_visita"] = (actividad.momento - visita.momento.transform("first")).dt.total_seconds() / 60
    actividad["eventos_visitante"] = por_visitante.cumcount() + 1
    actividad["dias_conocido"] = (actividad.momento - por_visitante.momento.transform("first")).dt.total_seconds() / 86400
    navegacion = ["eventos_visita", "productos_visita", "altas_visita", "minutos_visita",
                  "eventos_visitante", "dias_conocido"]
    resultado[navegacion] = observar(actividad, "visitorid", navegacion)

    for entidad in ["itemid", "visitorid"]:
        prefijo = "producto" if entidad == "itemid" else "visitante"
        # La etiqueta entra al historial solo cuando se completaron sus 24 horas.
        historial = casos[[entidad, "alta", "compra_en_24h"]].copy()
        historial["momento"] = historial.alta + ventana
        historial.sort_values("momento", inplace=True)
        grupo = historial.groupby(entidad, sort=False)
        historial["intentos"] = grupo.cumcount() + 1
        historial["compras"] = grupo.compra_en_24h.cumsum()
        previos = observar(historial, entidad, ["intentos", "compras"]).fillna(0)
        resultado[f"intentos_previos_{prefijo}"] = previos.intentos
        resultado[f"fraccion_compra_{prefijo}"] = previos.compras / previos.intentos.replace(0, np.nan)

    producto = actividad.groupby("itemid", sort=False)
    actividad["actividad_producto"] = producto.cumcount() + 1
    actividad["altas_producto"] = producto.es_alta.cumsum()
    actividad["compras_producto"] = actividad.event.eq("transaction").groupby(actividad.itemid, sort=False).cumsum()
    columnas = ["actividad_producto", "altas_producto", "compras_producto"]
    resultado[columnas] = observar(actividad, "itemid", columnas)
    resultado["hora_seno"] = np.sin(2 * np.pi * casos.alerta.dt.hour / 24)
    resultado["hora_coseno"] = np.cos(2 * np.pi * casos.alerta.dt.hour / 24)
    return resultado
