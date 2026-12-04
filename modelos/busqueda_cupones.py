"""Selección cronológica de señales, hiperparámetros y umbrales de oferta."""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from modelos.validacion import ajustar_y_puntuar, crear_bosque, separar_calibracion


def candidatas(base, nuevas):
    todas = [*base, *nuevas]
    historial_producto = {
        "actividad_producto", "altas_producto", "compras_producto",
        "fraccion_compra_producto", "intentos_previos_producto",
    }
    sin_producto = [columna for columna in todas if columna not in historial_producto]

    def boosting(hojas, minimo, l2):
        return HistGradientBoostingClassifier(
            max_leaf_nodes=hojas, min_samples_leaf=minimo, l2_regularization=l2,
            max_iter=120, learning_rate=0.06, early_stopping=False, random_state=42,
        )

    return {
        "Bosque de referencia": (crear_bosque(), base),
        "Boosting con señales originales": (boosting(15, 50, 3), base),
        "Boosting sin historial del producto": (boosting(15, 50, 3), sin_producto),
        "Boosting 7 hojas": (boosting(7, 100, 5), todas),
        "Boosting 15 hojas": (boosting(15, 50, 3), todas),
        "Boosting 31 hojas": (boosting(31, 35, 3), todas),
        "Bosque con señales nuevas": (crear_bosque(), todas),
        "Árboles aleatorios balanceados": (make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            ExtraTreesClassifier(
                n_estimators=160, max_features=0.8, min_samples_leaf=12,
                class_weight="balanced", n_jobs=2, random_state=42,
            ),
        ), todas),
        "Logística balanceada": (make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
            LogisticRegression(C=0.1, class_weight="balanced", max_iter=1500),
        ), todas),
    }


def corte_con_tope(compro, puntaje, tope=0.15):
    """Maximiza el alcance sin compra y desempata por menor oferta a compradores."""
    if not 0 <= tope <= 1:
        raise ValueError("El tope debe estar entre 0 y 1.")
    compro = np.asarray(compro, dtype=bool)
    if len(np.unique(compro)) != 2:
        raise ValueError("El corte requiere intentos con y sin compra.")
    a_compradores, alcance, cortes = roc_curve(~compro, -np.asarray(puntaje), drop_intermediate=False)
    permitidos = np.flatnonzero(a_compradores <= tope)
    mejor = permitidos[np.argmax(alcance[permitidos])]
    return -cortes[mejor]


def decisiones_temporales(datos, particiones, configuraciones, ventana):
    """Compara políticas de cupón en el período posterior a la elección del umbral."""
    elecciones = []
    comparaciones = []
    for particion in particiones:
        fold, _, _ = particion
        ajustar, calibrar, desarrollo, evaluar = separar_calibracion(datos, particion, ventana)
        y = calibrar.compra_en_24h
        curvas = []
        probabilidades = {}
        umbrales_15 = {}
        for nombre, (estimador, variables) in configuraciones.items():
            p = ajustar_y_puntuar(estimador, variables, ajustar, calibrar)
            probabilidades[nombre] = ajustar_y_puntuar(estimador, variables, desarrollo, evaluar)
            if nombre == "Boosting 7 hojas":
                comun = corte_con_tope(y, p)
                internos = pd.Series(p, index=calibrar.index)
                por_historial = {
                    historial: corte_con_tope(bloque.compra_en_24h, internos.loc[bloque.index])
                    for historial, bloque in calibrar.groupby(calibrar.pedidos_al_alertar.gt(0))
                    if bloque.compra_en_24h.nunique() == 2
                }
                cortes_cohorte = evaluar.pedidos_al_alertar.gt(0).map(por_historial).fillna(comun)
                umbrales_15[nombre] = (comun, cortes_cohorte)
            if nombre == "Bosque de referencia":
                ofertas_ref = p <= 0.08
                compradores_ref = ofertas_ref[y].mean()
                sin_compra_ref = ofertas_ref[~y].mean()
            fp, vp, cortes = roc_curve(~y, -p, drop_intermediate=False)
            curvas.append(pd.DataFrame({"modelo": nombre, "umbral": -cortes,
                                       "a_compradores": fp, "a_no_compradores": vp}))

        puntos = pd.concat(curvas, ignore_index=True)
        puntos["Equilibrio"] = (puntos.a_no_compradores + 1 - puntos.a_compradores) / 2
        criterios_ponderados = []
        for peso in (0.4, 0.3, 0.2, 0.6):
            criterio = f"Protección {peso:.0%}"
            criterios_ponderados.append(criterio)
            puntos[criterio] = ((1 - peso) * puntos.a_no_compradores
                                + peso * (1 - puntos.a_compradores))
        puntos["Mejorar ambas tasas"] = np.minimum(puntos.a_no_compradores - sin_compra_ref,
                                                    compradores_ref - puntos.a_compradores)

        def registrar(nombre, umbral, politica):
            return pd.DataFrame({
                "fold": fold, "politica": politica, "modelo": nombre, "umbral": umbral,
                "ofrecer": probabilidades[nombre] <= umbral,
                "compra": evaluar.compra_en_24h,
            }, index=evaluar.index)

        elecciones.append(registrar("Bosque de referencia", 0.08, "Referencia al 8 %"))
        for criterio in ["Equilibrio", *criterios_ponderados, "Mejorar ambas tasas"]:
            mejor = puntos.loc[puntos[criterio].idxmax()]
            elecciones.append(registrar(mejor.modelo, mejor.umbral, criterio))
        bosque_fijo = puntos.loc[puntos.modelo.eq("Bosque con señales nuevas")]
        mejor = bosque_fijo.loc[bosque_fijo["Mejorar ambas tasas"].idxmax()]
        elecciones.append(registrar(mejor.modelo, mejor.umbral, "Bosque fijo, mejorar ambas"))
        for nombre, curva in puntos.groupby("modelo", sort=False):
            mejor = curva.loc[curva.Equilibrio.idxmax()]
            filas = registrar(nombre, mejor.umbral, nombre)
            filas["puntaje_compra"] = probabilidades[nombre]
            if nombre in umbrales_15:
                filas["corte_comun_15"], filas["corte_por_historial_15"] = umbrales_15[nombre]
            comparaciones.append(filas)
    return pd.concat(elecciones), pd.concat(comparaciones)


def tasas_por_politica(decisiones, claves):
    conteos = decisiones.assign(
        ofertas_a_compradores=decisiones.ofrecer & decisiones.compra,
        ofertas_sin_compra=decisiones.ofrecer & ~decisiones.compra,
    ).groupby(claves, sort=False).agg(
        intentos=("compra", "size"), compradores=("compra", "sum"),
        FP=("ofertas_a_compradores", "sum"), VP=("ofertas_sin_compra", "sum"),
    )
    conteos["a compradores %"] = 100 * conteos.FP / conteos.compradores
    conteos["a no compradores %"] = 100 * conteos.VP / (conteos.intentos - conteos.compradores)
    conteos["balanced accuracy %"] = (100 + conteos["a no compradores %"] - conteos["a compradores %"]) / 2
    return conteos.round(2)
