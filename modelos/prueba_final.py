"""Prueba cronológica del candidato fijado en desarrollo. Ejecutar con python -m modelos.prueba_final."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from threadpoolctl import threadpool_limits

from datos.eventos import cargar_eventos, preparar_eventos, separar_desarrollo
from datos.oportunidades import construir_oportunidades, construir_variables
from datos.senales_alerta import senales_al_alertar
from datos.senales_categoria import senales_categoria
from modelos.configuraciones_6040 import configuraciones_6040
from modelos.evaluacion_6040 import resumen_6040
from modelos.validacion import ajustar_y_puntuar


VENTANA = pd.Timedelta(hours=24)
CANDIDATO = "Promedio de boosting y logística con splines · completo"


def preparar_muestra(raiz, eventos):
    intentos, _ = construir_oportunidades(eventos, pd.Timedelta(minutes=10), VENTANA)
    datos = construir_variables(eventos, intentos)
    pedidos = eventos.loc[eventos.event.eq("transaction"), ["visitorid", "momento", "transactionid"]]
    pedidos = pedidos.drop_duplicates(["visitorid", "transactionid"]).copy()
    pedidos["pedidos_al_alertar"] = pedidos.groupby("visitorid", sort=False).cumcount() + 1
    historial = pd.merge_asof(
        datos[["visitorid", "alerta"]].reset_index().sort_values("alerta"), pedidos,
        by="visitorid", left_on="alerta", right_on="momento", direction="backward",
    ).set_index("indice_oportunidad")
    datos["pedidos_al_alertar"] = historial.pedidos_al_alertar.reindex(datos.index).fillna(0).astype(int)
    primer_dia = eventos.groupby("visitorid").momento.min().dt.normalize()
    datos["actividad_en_fecha_anterior"] = datos.visitorid.map(primer_dia).lt(datos.alta.dt.normalize())
    base = [
        "vistas_previas_del_producto", "minutos_desde_ultima_vista_del_producto",
        "interacciones_entre_alta_y_alerta", "minutos_desde_alta_hasta_alerta",
        "vistas_de_otros_productos_entre_alta_y_alerta", "pedidos_al_alertar", "actividad_en_fecha_anterior",
    ]
    senales = senales_al_alertar(eventos, datos, VENTANA)
    categoria = senales_categoria(raiz, eventos, datos)
    modelo, columnas = configuraciones_6040(base, list(senales), list(categoria))[CANDIDATO]
    datos = datos.join(senales, validate="one_to_one").join(categoria, validate="one_to_one")
    datos["compra_en_7d"] = intentos.compra.le(intentos.alta + pd.Timedelta(days=7)).reindex(datos.index)
    return datos, modelo, columnas


def evaluar_prueba_final(raiz):
    registros, momentos, auditoria = cargar_eventos(raiz / "data/retailrocket/events.csv")
    limpios, _ = preparar_eventos(registros, momentos, auditoria)
    del registros, momentos
    eventos_dev, inicio_test = separar_desarrollo(limpios, None, pd.Timedelta(weeks=3))
    # Reconstruir desarrollo por separado reproduce el orden de eventos simultáneos del notebook.
    desarrollo, modelo, columnas = preparar_muestra(raiz, eventos_dev)
    del eventos_dev
    inicio_cal = inicio_test - pd.Timedelta(weeks=3)
    ajuste = desarrollo.loc[(desarrollo.alta + VENTANA).lt(inicio_cal)]
    calibracion = desarrollo.loc[desarrollo.alerta.ge(inicio_cal)]
    assert (ajuste.alta + VENTANA).max() < inicio_cal
    assert (desarrollo.alta + VENTANA).max() < inicio_test
    with threadpool_limits(limits=1):
        p_cal = ajustar_y_puntuar(modelo, columnas, ajuste, calibracion)
        fp, vp, cortes = roc_curve(~calibracion.compra_en_24h, -p_cal, drop_intermediate=False)
        umbral = -cortes[np.argmax(0.6 * vp + 0.4 * (1 - fp))]
        eventos = limpios.sort_values("momento")
        fin = eventos.momento.max()
        # Mantener el historial anterior al test para construir cada señal al tiempo de su alerta.
        muestra, _, cols_test = preparar_muestra(raiz, eventos)
        test = muestra.loc[muestra.alerta.ge(inicio_test)].copy()
        assert columnas == cols_test and (test.alta + VENTANA).max() <= fin
        test["ofrecer"] = ajustar_y_puntuar(modelo, columnas, desarrollo, test) <= umbral

    metricas = resumen_6040(test[["ofrecer"]], test.compra_en_24h).iloc[0]
    semana = test.loc[(test.alta + pd.Timedelta(days=7)).le(fin)]

    def tabla(bloque, etiqueta):
        return pd.crosstab(bloque[etiqueta], bloque.ofrecer).reindex(
            index=[False, True], columns=[True, False], fill_value=0
        ).set_axis(["sin compra", "con compra"]).set_axis(["con oferta", "sin oferta"], axis=1)

    tabla_semana = tabla(semana, "compra_en_7d")
    # Con un 20 % de descuento, cada venta recuperada aporta 0,80 del precio
    # y cada compra espontánea con cupón pierde 0,20. Misma recuperación en ambos grupos.
    equilibrio = 0.20 * tabla_semana.loc["con compra"] / (0.80 * tabla_semana.loc["sin compra"])
    return {
        "inicio_test": inicio_test, "fin_registro": fin, "inicio_calibracion": inicio_cal,
        "n_ajuste": len(ajuste), "n_calibracion": len(calibracion), "n_reajuste": len(desarrollo),
        "variables": len(columnas), "umbral": umbral, "n_test": len(test), "n_7d": len(semana),
        "metricas": metricas, "tabla_24h": tabla(test, "compra_en_24h"), "tabla_7d": tabla_semana,
        "recuperacion_equilibrio_vs_ninguno": equilibrio["con oferta"],
        "recuperacion_equilibrio_vs_todos": equilibrio["sin oferta"],
    }


if __name__ == "__main__":
    for nombre, valor in evaluar_prueba_final(Path(__file__).resolve().parents[1]).items():
        print(nombre, valor, sep="\n")
