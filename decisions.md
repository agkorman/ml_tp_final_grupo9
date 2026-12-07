# Decisiones del proyecto

## Qué cuenta como oportunidad

Tomamos la primera adición de cada visitante y producto. Si compra ese producto y después vuelve a agregarlo, abrimos otra oportunidad. Varias adiciones entre dos compras pertenecen al mismo intento. La hora de la adición, junto con el visitante y el producto, identifica la oportunidad. Una compra sin una nueva adición no genera una alerta de carrito.

## Cuándo hacemos la predicción

Evaluamos cada intento al completar la primera pausa de 10 minutos desde la última interacción del visitante en el sitio. Una vista de cualquier producto reinicia la espera. Si agrega el producto a las 14:00 y sigue navegando hasta las 16:00, la alerta se emite a las 16:10, siempre que todavía no lo haya comprado y sea la primera pausa. La alerta debe ocurrir antes de que se cumplan las 24 horas desde la adición, mientras la compra que queremos predecir todavía puede ocurrir.

## Qué cuenta como compra

La etiqueta `compra_en_24h` vale 1 si el visitante compra ese producto después de la alerta y hasta 24 horas desde la adición que inició el intento. Si se cumple el plazo sin compra, vale 0. Para comparar ese horizonte con una semana, usamos solo los intentos con siete días completos de seguimiento.

## A quién ofrecer el cupón

Tomamos la decisión en cada alerta, sin cupo diario. La referencia es ofrecer a todos los casos elegibles. En validación comparamos esa política con ofrecer cuando la probabilidad estimada de compra a 24 horas queda por debajo de un umbral o lo iguala. Revisamos la cobertura y las compras a siete días antes de elegir modelo y umbral.

## Por qué elegimos 60/40

Para elegir el modelo y el umbral damos 60 % de peso al alcance entre los intentos sin compra a 24 horas y 40 % a evitar cupones entre los que compraron. Al comparar los pesos sobre las nueve configuraciones iniciales, la regla 60/40 alcanzó al 77,48 % del primer grupo y al 52,39 % del segundo.

Pasar a 70/30 sumaría 2.097 intentos sin compra alcanzados y 346 descuentos a compradores. Con un cupón del 20 %, igual importe por venta, canje de todos los compradores seleccionados y la misma tasa de recuperación en ambas políticas, el cambio exige recuperar más del 4,13 % de los intentos sin compra seleccionados.

Como referencia, en un experimento aleatorizado en Asia la compra de artículos del carrito pasó del 0,75 % sin mensaje al 2,22 % con un cupón de US$6 en compras de al menos US$20. Equivale a una recuperación neta del 1,48 % respecto de los clientes sin compra del control. Elegimos 60/40 como opción conservadora. La campaña se envió entre 4 y 28 días después del abandono y midió compras durante tres días. [Gopalakrishnan y Park, *Retargeting Using Advertising and Promotions* (2021), tablas 3a y 4a](https://www.msi.org/wp-content/uploads/2021/09/MSI_Report_21-133-1.pdf).

## Candidato para la prueba final

En la búsqueda de 50 configuraciones, el promedio de boosting y regresión logística con splines obtuvo 66,92 puntos. Habría ofrecido cupón al 79,44 % de los intentos sin compra y al 51,85 % de los que compraron. Estos resultados de validación definieron el candidato para la prueba final.

## Resultado de las tres semanas reservadas

Calibramos el umbral en las últimas tres semanas de desarrollo con 6.380 oportunidades y lo fijamos en 0,1128052289. Reajustamos el mismo ensamble con los 40.648 casos de desarrollo. El test abarca del 28 de agosto al 18 de septiembre de 2015 (UTC) y contiene 6.631 alertas con desenlace completo a 24 horas.

| Desenlace a 24 horas | Con oferta | Sin oferta |
|---|---:|---:|
| Sin compra | 4.922 | 1.223 |
| Con compra | 246 | 240 |

Alcanzaríamos al 80,10 % de los intentos sin compra y evitaríamos ofertas en el 49,38 % de los que terminaron en compra. El puntaje 60/40 fue de **67,81**.

Para el escenario de facturación usamos los 4.692 casos de test con siete días completos. La regla seleccionó 3.460 sin compra y 200 con compra. Fuera de la selección quedaron 838 sin compra y 194 con compra. Suponemos un artículo de igual precio por intento, descuento del 20 %, canje completo y una tasa de recuperación común entre los casos sin compra que recibirían el cupón. Frente a no ofrecer, seleccionar cubre los descuentos cuando la recuperación supera `0,20 × 200 / (0,80 × 3.460)`, aproximadamente **1,45 %**. Extender la oferta al resto supera a seleccionar cuando la recuperación supera `0,20 × 194 / (0,80 × 838)`, aproximadamente **5,79 %**. En el intervalo intermedio la regla selectiva obtiene mayor facturación simulada que ambas alternativas. El piloto mediría el efecto real por visitante.

La prueba y los cruces se reproducen desde la raíz con `python -m modelos.prueba_final`. El notebook principal incluye la salida de la corrida.

## Segmentación exploratoria para la presentación

La hipótesis fue que visitantes con patrones de uso distintos podían beneficiarse de modelos especializados o de políticas de cupón diferenciadas. Definimos los grupos con información disponible al emitir la alerta y los comparamos sobre las mismas 13.666 oportunidades de los tres períodos de validación.

### Qué observamos

- **Historial de compra.** Las 1.127 oportunidades con una compra previa registrada tuvieron una mediana de 12 interacciones y 6 productos distintos en la visita. En las 12.539 oportunidades sin compra previa registrada, las medianas fueron 4 y 2. La conversión a 24 horas fue de 10,12 % y 7,92 %, respectivamente, con una tasa mayor para el grupo con compra previa en dos de los tres períodos.
- **Actividad acumulada.** Contamos las interacciones del visitante desde su primera aparición en el registro hasta la alerta. Los niveles bajo, medio y alto se definieron con los percentiles 50 y 90 de cada tramo de entrenamiento. La conversión fue de 6,09 % en actividad baja (7.165 oportunidades), 10,61 % en media (5.336) y 9,01 % en alta (1.165). En el grupo de alta actividad, el 59,06 % de las oportunidades ya tenía una compra previa registrada. Los perfiles de actividad e historial de compra se superponen.
- **Categoría del producto.** Vinculamos cada oportunidad con la categoría del producto que disparó la alerta, según el catálogo disponible a esa hora. Usamos los dos archivos de propiedades y `category_tree.csv` para agrupar en 15 categorías principales. Quedaron 534 oportunidades sin categoría registrada. La categoría `1600` convirtió al 5,76 % (1.891 oportunidades), por debajo de `140` en los tres folds. La categoría `140` convirtió al 8,15 % (4.110 oportunidades).

### Qué probamos

**Dos modelos especializados por historial de compra.** Entrenamos dos Random Forest, uno para visitantes con compra previa registrada y otro para el resto. Los dos bosques obtuvieron 62,23 % de exactitud balanceada, frente a 62,45 % de un único bosque global con las variables ampliadas. [Comparación de modelos en el notebook principal](notebooks/02_repaso_tp.ipynb)

**Un predictor común con umbrales por perfil.** Usamos el mismo ensamble exploratorio de boosting y regresión logística con splines, ponderado 2:1, para puntuar las mismas oportunidades. Comparamos un umbral global con cortes específicos por historial de compra y por actividad. Los umbrales se calibraron antes de cada fold. El puntaje 60/40 combina el alcance de los intentos sin compra y la proporción de compradores a quienes se evitaría dar un cupón.

| Política | Casos sin compra alcanzados | Ofertas a casos con compra | Puntaje 60/40 | Diferencia frente al umbral global |
|---|---:|---:|---:|---:|
| Umbral global | 9.629 | 527 | 66,96 | Referencia |
| Umbral por historial de compra | 9.847 | 561 | 66,77 | −0,19 |
| Umbral por actividad acumulada | 10.060 | 643 | 64,83 | −2,13 |

El intervalo pareado del 95 % por visitante fue de −0,71 a +0,29 puntos para el historial de compra y de −3,28 a −1,06 para la actividad. Ambos esquemas segmentados alcanzaron más casos sin compra y también habrían asignado más descuentos a compradores.

**Umbrales por categoría del producto.** Para esta comparación usamos el ensamble del equipo con pesos iguales y las mismas 13.666 oportunidades. En cada fold fijamos umbrales específicos para las siete categorías que tenían al menos 300 casos y 25 compras en calibración. Usamos el umbral global para las demás. Probamos dos criterios para elegir los cortes: maximizar el puntaje 60/40 dentro de cada categoría o maximizar la contribución de cada categoría al puntaje global.

| Política | Casos sin compra alcanzados | Ofertas a casos con compra | Puntaje 60/40 |
|---|---:|---:|---:|
| Umbral global | 9.977 | 574 | 66,92 |
| Cortes por categoría según el puntaje de cada grupo | 9.655 | 542 | 66,54 |
| Cortes por categoría según su contribución al puntaje global | 9.696 | 546 | 66,59 |

La variante de mayor puntaje entre las segmentadas ganó en uno de los tres folds. En el total quedó 0,33 puntos por debajo del umbral global, con un intervalo pareado del 95 % por visitante de −1,32 a +0,67 puntos.

**Mensaje para la diapositiva.** Encontramos patrones distintos por historial de compra, actividad y categoría de producto. Probamos bosques especializados por historial y umbrales específicos para cada tipo de grupo. Cada variante quedó por debajo de su referencia global en validación. El uso de categoría como variable del predictor y el análisis de errores por grupo fueron los aportes que conservamos.

## Momento del envío del cupón

El modelo hace la predicción al cumplirse diez minutos de inactividad. Si selecciona la oportunidad, la tienda puede programar el envío para el minuto 30 o 60 desde la última actividad que inició esa pausa. Justo antes de enviar, verifica si el visitante sigue sin haber comprado ese producto. Por ejemplo, si la última interacción fue a las 14:00, el modelo decide a las 14:10 y una compra registrada a las 14:24 cancela el envío programado para las 14:30.

Simulamos los tres horarios sobre las mismas 13.666 oportunidades de validación. El ensamble con pesos iguales y su umbral por fold seleccionaron 10.551 ofertas, de las cuales 574 correspondían a compras observadas dentro de las 24 horas desde el alta. Mantuvimos esa selección para los tres horarios y contamos las ofertas que se habrían cancelado por una compra registrada a la hora prevista de envío o antes.

| Envío desde la última actividad | Ofertas a casos con compra observada | Cupones cancelados frente al minuto 10 |
|---|---:|---:|
| Minuto 10 | 574 | 0 |
| Minuto 30 | 287 | 287 (50,0 %) |
| Minuto 60 | 180 | 394 (68,6 %) |

**Mensaje para la diapositiva.** Esperar 20 minutos después de la predicción habría permitido cancelar la mitad de los cupones que iban a casos con compra observada. Una comparación entre enviar en el minuto 10 y en el 30 permitiría medir en un piloto el efecto de esa espera sobre las compras adicionales y el margen.
