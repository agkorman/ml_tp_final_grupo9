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

En la búsqueda de 50 configuraciones, el promedio de boosting y regresión logística con splines obtuvo 66,92 puntos. Habría ofrecido cupón al 79,44 % de los intentos sin compra y al 51,85 % de los que compraron. Son resultados de validación. Queda fijar el umbral en desarrollo y evaluar el candidato en las tres semanas reservadas.
