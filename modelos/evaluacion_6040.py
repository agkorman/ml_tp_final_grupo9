"""Comparación temporal de configuraciones para el criterio de oferta 60/40."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from threadpoolctl import threadpool_limits

from modelos.validacion import ajustar_y_puntuar, separar_calibracion


def evaluar_fold_6040(datos, particion, catalogo, anteriores, ventana):
    """Selecciona modelo y corte con las últimas tres semanas anteriores al fold."""
    fold, _, _ = particion
    ajuste, interno, desarrollo, evaluar = separar_calibracion(datos, particion, ventana)
    metricas = []
    ofertas = pd.DataFrame(index=evaluar.index)

    with threadpool_limits(limits=1):
        for nombre, (estimador, columnas) in catalogo.items():
            p_interno = ajustar_y_puntuar(estimador, columnas, ajuste, interno)
            fp, vp, cortes = roc_curve(~interno.compra_en_24h, -p_interno, drop_intermediate=False)
            objetivo = 0.6 * vp + 0.4 * (1 - fp)
            posicion = np.argmax(objetivo)
            umbral = -cortes[posicion]
            p_externo = ajustar_y_puntuar(estimador, columnas, desarrollo, evaluar)
            ofertas[nombre] = p_externo <= umbral
            metricas.append({
                "fold": fold, "modelo": nombre, "umbral": umbral,
                "puntaje_interno": 100 * objetivo[posicion],
            })

    detalles = pd.DataFrame(metricas).set_index("modelo")
    selecciones = {}
    for regla, candidatos in [("Búsqueda anterior", anteriores), ("Búsqueda ampliada", catalogo)]:
        nombre = detalles.loc[list(candidatos), "puntaje_interno"].idxmax()
        selecciones[regla] = nombre
        ofertas[regla] = ofertas[nombre]
    ofertas.insert(0, "fold", fold)
    return ofertas, detalles.reset_index(), pd.Series(selecciones, name=fold)


def resumen_6040(ofertas, y):
    """Calcula alcance y descuentos a compradores usando el denominador de cada clase."""
    y = y.loc[ofertas.index]
    fp = ofertas.loc[y].sum()
    vp = ofertas.loc[~y].sum()
    alcance = 100 * vp / (~y).sum()
    a_compradores = 100 * fp / y.sum()
    return pd.DataFrame({
        "sin compra alcanzados": vp,
        "compradores con cupón": fp,
        "alcance %": alcance,
        "a compradores %": a_compradores,
        "puntaje 60/40": 0.6 * alcance + 0.4 * (100 - a_compradores),
    })


def simular_horarios_envio(intentos, ofertas):
    """Cuenta cancelaciones por compras observadas al enviar a los 10, 30 o 60 minutos."""
    seleccion = intentos.loc[ofertas[ofertas].index]
    compradores = seleccion.loc[seleccion["compra_en_24h"]]
    total = len(compradores)
    resultados = []
    for minuto in (10, 30, 60):
        envio = compradores["inicio_silencio"] + pd.Timedelta(minutes=minuto)
        cancelados = int(compradores["compra"].le(envio).sum())
        resultados.append({
            "minutos desde la última actividad": minuto,
            "ofertas a casos con compra observada": total - cancelados,
            "cupones cancelados": cancelados,
            "cancelados %": 100 * cancelados / total if total else np.nan,
        })
    return pd.DataFrame(resultados).set_index("minutos desde la última actividad")


def intervalo_pareado_6040(ofertas, datos, candidato, replicas=2000):
    """Intervalo del 95 % para la diferencia de puntajes, remuestreando visitantes completos."""
    datos = datos.loc[ofertas.index]
    y = datos.compra_en_24h
    delta = ofertas[candidato].astype(int) - ofertas["Búsqueda anterior"].astype(int)
    grupos = pd.DataFrame({
        "sin": (~y).astype(int), "con": y.astype(int),
        "delta_sin": delta * ~y, "delta_con": delta * y,
    }).groupby(datos.visitorid).sum().to_numpy()
    rng = np.random.default_rng(42)
    diferencias = []
    for _ in range(replicas):
        sin, con, delta_sin, delta_con = grupos[rng.integers(len(grupos), size=len(grupos))].sum(axis=0)
        diferencias.append(60 * delta_sin / sin - 40 * delta_con / con)
    return np.quantile(diferencias, [0.025, 0.975])
