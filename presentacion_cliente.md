# ¿A quién le conviene ofrecer un cupón cuando queda una compra pendiente?

**Grupo 9 · Presentación para el equipo de e-commerce · 5 minutos**

### La decisión que tiene que tomar el comercio · 45 segundos

Alguien agrega un producto al carrito, deja de navegar y la compra queda pendiente. Podemos ofrecerle un 20 % de descuento para que vuelva. A veces eso alcanza para cerrar la venta. Otras veces la persona iba a volver igual y habríamos cobrado el precio completo. Queremos decidir en qué casos vale la pena hacer la oferta.

### Qué vería un cliente · 1 minuto

Imaginemos a una clienta que agrega unas zapatillas a las 14:00 y sigue mirando productos hasta las 14:20. Recién a las 14:30 se cumplen diez minutos sin actividad. Si todavía tiene la compra pendiente, el sistema estima la posibilidad de que compre esas zapatillas dentro de las 24 horas desde que las agregó.

Usamos dos modelos entrenados con el historial de la tienda. Uno reconoce combinaciones de acciones, como volver a mirar el mismo producto después de agregarlo. El otro estima cómo cambia la probabilidad de compra según las vistas del producto, el tiempo desde la última vista y los pedidos previos. Promediamos sus estimaciones. Si el resultado cae por debajo del corte elegido o lo iguala, Marketing puede ofrecer el cupón por un canal habilitado. Antes del envío se comprueba otra vez si la compra sigue pendiente.

### Qué aprendimos al revisar 13.666 intentos · 1 minuto y medio

Una pausa admite muchas explicaciones. Saber qué miró la persona antes de irse ayuda a interpretar esa pausa. Por ejemplo, distinguimos si siguió viendo artículos de la categoría que había agregado. Al comparar modelos con la misma configuración, incluir información de categoría mejoró el resultado en 14 de 15 comparaciones.

| Qué pasó en el historial | ¿En cuántos intentos habría ofrecido cupón el sistema? |
|---|---:|
| El producto quedó sin comprar en 24 horas | **9.977 de 12.559 (79,44 %)** |
| El producto se compró dentro de las 24 horas | **574 de 1.107 (51,85 %)** |

Frente a ofrecer a todos, la propuesta habría evitado **533 cupones** en intentos que terminaron en compra. A cambio, habría dejado sin oferta **2.582 intentos** que seguían sin compra. Elegimos dar más peso al alcance porque buscamos ventas adicionales entre quienes dejan el producto pendiente.

### Hasta dónde confiar en la recomendación · 1 minuto

Comparamos 50 configuraciones con datos de un comercio de 2015. La propuesta mejoró frente a nuestra regla predictiva anterior en dos de tres períodos. En el tercero rindió peor. Queda una prueba final con fechas posteriores que reservamos para comprobar el resultado. También habrá que verificar si el sistema llega a las personas que pueden recibir el mensaje por el canal elegido.

El historial registra compras y navegación. Para saber cuánto dinero aporta el cupón nos faltan los importes pagados y la respuesta a una oferta real. Además, algunas personas vuelven después de las 24 horas y pagan sin incentivo. Contar cada compra posterior al mensaje como una venta recuperada sobreestimaría el beneficio.

### Qué decisión proponemos · 45 segundos

Recomendamos evaluar el candidato en el período reservado. Si mantiene su desempeño, la propuesta para el comercio es hacer un piloto. Asignaríamos al azar a los visitantes habilitados a tres grupos: aplicar la regla, ofrecer a todos los elegibles o mantener la experiencia habitual sin oferta. Cada visitante permanecería en su grupo durante la prueba.

Compararíamos la **facturación después de descuentos por visitante asignado** durante los siete días siguientes a su primera alerta. El promedio incluye a quienes gastan cero. Con ese resultado decidiríamos si ampliar la campaña. El puntaje solo sirve para decidir sobre esta oferta. Las bajas de contacto se respetan en todos los grupos y el precio de lista se mantiene para todos.
