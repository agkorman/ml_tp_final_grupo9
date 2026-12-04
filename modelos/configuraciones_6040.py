"""Configuraciones para la búsqueda cronológica con el criterio comercial 60/40."""

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    QuantileTransformer,
    SplineTransformer,
    StandardScaler,
)
from sklearn.svm import LinearSVC


def _log_con_signo(x):
    return np.sign(x) * np.log1p(np.abs(x))


def _logistica(representacion, c):
    pasos = [SimpleImputer(strategy="median", add_indicator=True)]
    if representacion == "log":
        pasos.append(FunctionTransformer(_log_con_signo))
    else:
        pasos.extend([
            QuantileTransformer(n_quantiles=128, subsample=10000, random_state=42),
            SplineTransformer(n_knots=5, degree=2, include_bias=False),
        ])
    pasos.extend([StandardScaler(), LogisticRegression(C=c, max_iter=600)])
    return make_pipeline(*pasos)


def configuraciones_6040(base, nuevas, categoria):
    """Catálogo adicional de modelos y las columnas que usa cada uno."""
    anteriores = [*base, *nuevas]
    completas = [*anteriores, *categoria]
    bloques = {"sin categoría": anteriores, "completo": completas}
    configs = {}

    bloques_boosting = {**bloques, "base + categoría": [*base, *categoria]}
    for bloque, columnas in bloques_boosting.items():
        for hojas, minimo, l2, tasa, rondas in [
            (4, 90, 10, 0.06, 140),
            (7, 40, 1, 0.05, 180),
            (10, 75, 8, 0.05, 150),
            (15, 35, 2, 0.04, 220),
            (23, 90, 12, 0.04, 150),
            (31, 100, 15, 0.03, 220),
        ]:
            nombre = f"Boosting {hojas} hojas · {rondas} rondas · {bloque}"
            configs[nombre] = HistGradientBoostingClassifier(
                max_leaf_nodes=hojas, min_samples_leaf=minimo, l2_regularization=l2,
                learning_rate=tasa, max_iter=rondas, early_stopping=False, random_state=42,
            ), columnas

    for bloque, columnas in bloques.items():
        for profundidad, minimo, fraccion in [(6, 20, 0.8), (10, 30, 0.6), (14, 12, 0.5)]:
            nombre = f"Bosque profundidad {profundidad} · hoja {minimo} · {bloque}"
            configs[nombre] = make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                RandomForestClassifier(
                    n_estimators=100, max_depth=profundidad, min_samples_leaf=minimo,
                    max_features=fraccion, n_jobs=2, random_state=42,
                ),
            ), columnas
        for minimo, peso in [(12, None), (35, "balanced")]:
            nombre = f"ExtraTrees hoja {minimo} · {bloque}"
            configs[nombre] = make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                ExtraTreesClassifier(
                    n_estimators=110, max_features=0.9, min_samples_leaf=minimo,
                    class_weight=peso, n_jobs=2, random_state=42,
                ),
            ), columnas
        for representacion, c in [("log", 0.2), ("splines", 0.02), ("splines", 0.3)]:
            nombre = f"Logística {representacion} · C={c} · {bloque}"
            configs[nombre] = _logistica(representacion, c), columnas

    configs["Promedio de boosting y logística con splines · completo"] = VotingClassifier(
        estimators=[
            ("boosting", configs["Boosting 10 hojas · 150 rondas · completo"][0]),
            ("logistica", configs["Logística splines · C=0.02 · completo"][0]),
        ],
        voting="soft",
    ), completas

    for c in (0.1, 1.0):
        configs[f"SVM RBF aproximado · C={c} · completo"] = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            QuantileTransformer(n_quantiles=128, subsample=10000, random_state=42),
            StandardScaler(),
            RBFSampler(gamma="scale", n_components=192, random_state=42),
            LinearSVC(C=c, dual=False, max_iter=1200, random_state=42),
        ), completas
    for contraccion in ("auto", 0.2):
        configs[f"LDA contracción {contraccion} · completo"] = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            FunctionTransformer(_log_con_signo),
            StandardScaler(),
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage=contraccion),
        ), completas
    for bloque, columnas in bloques.items():
        configs[f"Naive Bayes gaussiano · {bloque}"] = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            FunctionTransformer(_log_con_signo),
            StandardScaler(),
            GaussianNB(var_smoothing=0.01),
        ), columnas
    return configs
