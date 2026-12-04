"""Validación temporal de modelos y políticas de oferta."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def crear_folds(tabla_oportunidades, inicio_validaciones, inicio_prueba, ventana_compra):
    """Prepara folds acumulativos con etiquetas observables antes de cada corte."""
    if inicio_prueba <= inicio_validaciones[-1]:
        raise ValueError("El corte de prueba debe ser posterior al inicio de la última validación.")

    cortes = list(inicio_validaciones) + [inicio_prueba]
    fin_etiqueta = tabla_oportunidades["alta"] + ventana_compra
    hora_alerta = tabla_oportunidades["alerta"]
    particiones = []
    conteos = []
    for fold, (inicio, fin) in enumerate(zip(cortes, cortes[1:]), start=1):
        candidato_train = hora_alerta.lt(inicio)
        candidato_validacion = hora_alerta.ge(inicio) & hora_alerta.lt(fin)
        train = tabla_oportunidades.loc[candidato_train & fin_etiqueta.lt(inicio)]
        validacion = tabla_oportunidades.loc[candidato_validacion & fin_etiqueta.lt(fin)]
        assert train.index.intersection(validacion.index).empty
        assert fin_etiqueta.loc[train.index].max() < validacion["alerta"].min()
        assert fin_etiqueta.loc[validacion.index].max() < inicio_prueba
        particiones.append((fold, train, validacion))
        conteos.append({
            "fold": fold,
            "inicio_validacion_utc": inicio,
            "fin_validacion_utc": fin,
            "entrenamiento": len(train),
            "validacion": len(validacion),
            "etiquetas_incompletas_entrenamiento": int(candidato_train.sum()) - len(train),
            "etiquetas_incompletas_validacion": int(candidato_validacion.sum()) - len(validacion),
        })

    return particiones, pd.DataFrame(conteos).set_index("fold")


def separar_calibracion(datos, particion, ventana):
    """Reserva los últimos 21 días del entrenamiento para elegir el modelo y su umbral."""
    _, train, validacion = particion
    desarrollo = datos.loc[train.index]
    evaluar = datos.loc[validacion.index]
    inicio = evaluar.alerta.min() - pd.Timedelta(days=21)
    ajuste = desarrollo.loc[(desarrollo.alta + ventana).lt(inicio)]
    calibracion = desarrollo.loc[desarrollo.alerta.ge(inicio)]
    assert (ajuste.alta + ventana).max() < calibracion.alerta.min()
    assert (calibracion.alta + ventana).max() < evaluar.alerta.min()
    assert evaluar.index.is_unique and desarrollo.index.intersection(evaluar.index).empty
    return ajuste, calibracion, desarrollo, evaluar


def ajustar_y_puntuar(estimador, columnas, entrenamiento, destino):
    modelo = clone(estimador).fit(entrenamiento[columnas], entrenamiento.compra_en_24h)
    if hasattr(modelo, "predict_proba"):
        puntajes = modelo.predict_proba(destino[columnas])[:, 1]
    else:
        puntajes = modelo.decision_function(destino[columnas])
    if not np.isfinite(puntajes).all():
        raise ValueError(f"{type(estimador).__name__} produjo puntajes inválidos.")
    return puntajes


def crear_bosque():
    """Bosque de referencia, con imputación de faltantes aprendida en entrenamiento."""
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=25, random_state=42,
        ),
    )


def predecir_por_fold(particiones, entradas):
    """Obtiene probabilidades fuera de muestra, con un ajuste por modelo y fold."""
    predicciones = {}
    for fold, train, validacion in particiones:
        modelos = {
            "Regresión logística": make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                StandardScaler(),
                LogisticRegression(max_iter=1000),
            ),
            "Árboles potenciados": HistGradientBoostingClassifier(
                max_leaf_nodes=7,
                max_iter=80,
                l2_regularization=1,
                early_stopping=False,
                random_state=42,
            ),
            "Random Forest": crear_bosque(),
        }
        probabilidades = pd.DataFrame(index=validacion.index)
        for nombre, modelo in modelos.items():
            probabilidades[nombre] = ajustar_y_puntuar(modelo, entradas, train, validacion)
        predicciones[fold] = probabilidades
    return predicciones


def evaluar_politicas(particiones, entradas, cupo_diario, *, predicciones=None):
    """Compara las dos referencias y los modelos bajo el mismo cupo por día."""
    if predicciones is None:
        particiones = list(particiones)
        predicciones = predecir_por_fold(particiones, entradas)
    comparacion_politicas = []
    selecciones_validacion = []
    for fold, _, validacion in particiones:
        probabilidades = predicciones[fold]
        if not probabilidades.index.equals(validacion.index):
            raise ValueError(f"Las predicciones no coinciden con las oportunidades del fold {fold}.")
        candidatos = validacion.assign(dia=validacion["alerta"].dt.date)
        cupo_disponible = candidatos.groupby("dia").size().clip(upper=cupo_diario).sum()
        desempate = ["alerta", "visitorid", "itemid"]
        ordenes = {
            "Orden de llegada": desempate,
            "Menos vistas previas": [entradas[0], *desempate],
        }
        candidatos = candidatos.join(probabilidades, validate="one_to_one")
        for nombre in probabilidades:
            ordenes[nombre] = [nombre, *desempate]

        for politica, orden in ordenes.items():
            seleccion = candidatos.sort_values(orden).groupby("dia", sort=False).head(cupo_diario)
            assert len(seleccion) == cupo_disponible
            selecciones_validacion.append(
                seleccion[["compra_en_24h"]]
                .reset_index().assign(fold=fold, politica=politica)
            )
            sin_compra = int((~seleccion["compra_en_24h"]).sum())
            comparacion_politicas.append({
                "fold": fold,
                "politica": politica,
                "ofertas": len(seleccion),
                "casos_sin_compra": sin_compra,
                "sin_compra_pct": 100 * sin_compra / len(seleccion),
            })

    return pd.DataFrame(comparacion_politicas), pd.concat(selecciones_validacion, ignore_index=True)


def resumir_validacion(resultados_validacion):
    """Compara los totales de cada método con las reglas de referencia."""
    total_validacion = resultados_validacion.groupby("politica", sort=False)[
        ["ofertas", "casos_sin_compra"]
    ].sum()
    total_validacion["sin_compra_pct"] = (
        100 * total_validacion["casos_sin_compra"] / total_validacion["ofertas"]
    )
    total_validacion["casos_adicionales_vs_orden_llegada"] = (
        total_validacion["casos_sin_compra"]
        - total_validacion.loc["Orden de llegada", "casos_sin_compra"]
    )
    total_validacion["casos_adicionales_vs_menos_vistas"] = (
        total_validacion["casos_sin_compra"]
        - total_validacion.loc["Menos vistas previas", "casos_sin_compra"]
    )
    return total_validacion


def comparar_selecciones(selecciones, total_validacion):
    """Contrasta los casos en que cada modelo difiere de la regla de vistas."""
    claves_seleccion = ["fold", "indice_oportunidad"]
    referencia = selecciones.loc[selecciones["politica"].eq("Menos vistas previas")]
    indice_referencia = pd.MultiIndex.from_frame(referencia[claves_seleccion])
    diferencias = []
    modelos = total_validacion.index.drop(["Orden de llegada", "Menos vistas previas"])
    for nombre in modelos:
        eleccion = selecciones.loc[selecciones["politica"].eq(nombre)]
        indice_eleccion = pd.MultiIndex.from_frame(eleccion[claves_seleccion])
        solo_modelo = eleccion.loc[~indice_eleccion.isin(indice_referencia)]
        solo_vistas = referencia.loc[~indice_referencia.isin(indice_eleccion)]
        assert len(solo_modelo) == len(solo_vistas)
        diferencia = int(solo_vistas["compra_en_24h"].sum() - solo_modelo["compra_en_24h"].sum())
        assert diferencia == total_validacion.loc[nombre, "casos_adicionales_vs_menos_vistas"]
        diferencias.append({
            "modelo": nombre,
            "casos_comunes": len(eleccion) - len(solo_modelo),
            "casos_reemplazados": len(solo_modelo),
            "compras_entre_casos_solo_modelo": int(solo_modelo["compra_en_24h"].sum()),
            "compras_entre_casos_solo_vistas": int(solo_vistas["compra_en_24h"].sum()),
            "diferencia_en_casos_sin_compra": diferencia,
        })

    return pd.DataFrame(diferencias).set_index("modelo")
