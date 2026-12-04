# TP final de Aprendizaje Automático · Grupo 9

Estudiamos cuándo ofrecer un cupón a un visitante que dejó un producto en el carrito. La predicción se hace tras diez minutos sin actividad y la etiqueta indica si compró ese producto dentro de las 24 horas desde que lo agregó.

El [notebook principal](notebooks/02_repaso_tp.ipynb) reúne el análisis, la comparación de modelos con el criterio 60/40 y la propuesta de uso. Las [decisiones](decisions.md) y la [presentación para el comercio](presentacion_cliente.md) resumen el proyecto. La [exploración de eventos](notebooks/01_exploracion_eventos.ipynb) y el [experimento inicial con cupo diario](eda_oportunidades.ipynb) se pueden consultar por separado.

## Reproducir el análisis

1. Con Python 3.13, crear y activar un entorno virtual. Instalar las dependencias con `python -m pip install -r requirements.txt jupyterlab`.
2. Descargar el [dataset de Retailrocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) y colocar `events.csv`, `item_properties_part1.csv` e `item_properties_part2.csv` en `data/retailrocket/`.
3. Desde la raíz, abrir el notebook con `python -m jupyterlab notebooks/02_repaso_tp.ipynb` y ejecutar las celdas en orden. El notebook parte de los CSV y reserva las últimas tres semanas para la evaluación final.
