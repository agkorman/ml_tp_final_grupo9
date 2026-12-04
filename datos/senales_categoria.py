"""Señales de navegación según la categoría conocida en el momento de cada evento."""

from pathlib import Path

import pandas as pd


def _catalogo(raiz, hasta):
    partes = []
    columnas = ["timestamp", "itemid", "value"]
    tipos = {"timestamp": "int64", "itemid": "int64", "property": "string", "value": "string"}
    for nombre in ["item_properties_part1.csv", "item_properties_part2.csv"]:
        ruta = Path(raiz) / "data" / "retailrocket" / nombre
        with pd.read_csv(
            ruta, usecols=[*columnas, "property"], dtype=tipos, chunksize=250_000
        ) as bloques:
            for bloque in bloques:
                categoria = bloque.loc[bloque["property"].eq("categoryid"), columnas]
                partes.append(categoria.astype({"value": "int64"}))
    catalogo = pd.concat(partes, ignore_index=True).rename(columns={"value": "categoria"})
    catalogo["momento"] = pd.to_datetime(catalogo.timestamp, unit="ms", utc=True).dt.as_unit("ns")
    columnas = ["itemid", "momento", "categoria"]
    return catalogo.loc[catalogo.momento.le(hasta), columnas].sort_values("momento")


def senales_categoria(raiz, eventos, casos):
    """Devuelve una fila por intento. Las categorías faltantes conservan sus señales nulas."""
    ultima_alerta = casos.alerta.max()
    catalogo = _catalogo(raiz, ultima_alerta)
    actividad = eventos.loc[eventos.momento.le(ultima_alerta), ["momento", "itemid", "visitorid", "event"]]
    actividad = pd.merge_asof(actividad.sort_values("momento"), catalogo, by="itemid", on="momento")
    clave = casos.index.name
    cortes = casos[["alta", "alerta", "visitorid", "itemid"]].reset_index().sort_values("alerta")
    cortes = pd.merge_asof(cortes, catalogo, by="itemid", left_on="alerta", right_on="momento")
    cortes["categoria"] = cortes.categoria.fillna(-1).astype("int64")
    desconocida = cortes.set_index(clave).categoria.eq(-1)
    actividad = actividad.loc[actividad.categoria.notna()].copy()
    actividad["categoria"] = actividad.categoria.astype("int64")
    actividad["vista"] = actividad.event.eq("view")
    actividad["alta_producto"] = actividad.event.eq("addtocart")
    actividad["compra_producto"] = actividad.event.eq("transaction")

    def consultar(historia, grupo, instante, columnas):
        izquierda = cortes[[clave, instante, *grupo]].sort_values(instante)
        derecha = historia[["momento", *grupo, *columnas]]
        cruce = pd.merge_asof(izquierda, derecha, by=grupo, left_on=instante, right_on="momento")
        return cruce.set_index(clave)[columnas].reindex(casos.index).fillna(0)

    grupo = ["visitorid", "categoria"]
    contadores = ["vista", "alta_producto", "compra_producto"]
    historial = actividad[["momento", *grupo]].join(actividad.groupby(grupo, sort=False)[contadores].cumsum())
    inicial = consultar(historial, grupo, "alta", ["vista", "alta_producto"])
    final = consultar(historial, grupo, "alerta", contadores)
    resultado = pd.DataFrame(index=casos.index)
    resultado["vistas_categoria_hasta_alta"] = inicial.vista
    resultado["vistas_categoria_tras_alta"] = final.vista - inicial.vista
    resultado["altas_categoria_tras_alta"] = final.alta_producto - inicial.alta_producto
    resultado["compras_visitante_categoria"] = final.compra_producto

    por_categoria = actividad[["momento", "categoria"]].join(
        actividad.groupby("categoria", sort=False)[contadores].cumsum()
    )
    globales = consultar(por_categoria, ["categoria"], "alerta", contadores)
    resultado["transacciones_por_alta_categoria"] = globales.compra_producto / globales.alta_producto.replace(0, float("nan"))
    resultado["altas_por_vista_categoria"] = globales.alta_producto / globales.vista.replace(0, float("nan"))
    resultado.loc[desconocida.reindex(casos.index), :] = float("nan")
    return resultado
