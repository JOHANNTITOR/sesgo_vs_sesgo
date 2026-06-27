# 🧠 Comprendiendo el concepto de **Sesgo (Bias)** en Machine Learning y Redes Neuronales

> Aunque ambos conceptos utilizan la palabra **bias**, representan ideas completamente distintas. Comprender esta diferencia evita una de las confusiones más frecuentes al comenzar a estudiar la IA.

---

# Introducción

Durante el estudio del aprendizaje automático es habitual encontrar la palabra **bias** en diferentes contextos.

Por ejemplo:

* El modelo presenta **alto sesgo**.
* La neurona posee un **bias**.

Aunque ambas expresiones utilizan exactamente la misma palabra en inglés, **no significan lo mismo**.

Este documento explica ambas definiciones y cuándo corresponde utilizar cada una.

---

# 1. Sesgo (Bias) como error de aprendizaje

## Definición

En Machine Learning clásico, el **sesgo** representa la tendencia de un modelo a simplificar demasiado el problema.

Un modelo con mucho sesgo es incapaz de aprender correctamente la relación existente entre las variables de entrada y la salida esperada.

En otras palabras:

> El modelo **aprende demasiado poco**.

Este fenómeno recibe el nombre de **Underfitting (subajuste)**.

---

## Ejemplo

Supongamos que deseamos estimar el precio de un arriendo únicamente utilizando la superficie.

| Superficie | Arriendo |
| ---------- | -------: |
| 50 m²      | $350.000 |
| 70 m²      | $450.000 |
| 90 m²      | $620.000 |
| 120 m²     | $900.000 |

Los datos reales presentan una relación compleja.

Sin embargo, entrenamos únicamente una regresión lineal.

El modelo intentará representar todos los datos mediante una sola recta.

```text
Precio
 ^
 |                         ●
 |                    ●
 |               ●
 |          ●
 +-------------------------------> Superficie
```

El modelo no consigue seguir correctamente la tendencia.

Su error será elevado.

No porque los datos estén mal, sino porque **el modelo es demasiado simple**.

Eso es un modelo con **alto sesgo**.

---

## Características del alto sesgo

* Aprende poco.
* Simplifica excesivamente el problema.
* Comete errores incluso sobre los datos de entrenamiento.
* Generaliza mal porque nunca aprendió correctamente.

---

## Ejemplo en código

```python
from sklearn.linear_model import LinearRegression

modelo = LinearRegression()

modelo.fit(X, y)
```

Si el problema requiere una relación mucho más compleja que una recta, el modelo tendrá un alto sesgo.

---

# 2. Bias dentro de una neurona

Ahora aparece el segundo significado.

En redes neuronales, el **bias** no representa un error.

Es simplemente un **parámetro matemático** que cada neurona aprende durante el entrenamiento.

La operación de una neurona puede escribirse como:

[
y = w_1x_1 + w_2x_2 + ... + b
]

donde:

* **x** → entradas
* **w** → pesos
* **b** → bias

---

## ¿Qué hace el bias?

El bias desplaza la función aprendida por la neurona.

Sin él, una recta siempre debería pasar por el origen.

Con bias, la neurona puede ajustar libremente su posición.

---

## Ejemplo

Sin bias:

[
y = 3x
]

La recta siempre pasa por el punto (0,0).

Con bias:

[
y = 3x + 10
]

Ahora la recta comienza diez unidades más arriba.

Este pequeño cambio aumenta enormemente la capacidad de aprendizaje de la red neuronal.

---

## Ejemplo en código

```python
superficie = 80

peso = 5000

bias = 100000

precio = superficie * peso + bias
```

Resultado:

```
80 × 5000 + 100000 = 500000
```

Si eliminamos el bias:

```python
precio = superficie * peso
```

obtenemos:

```
400000
```

El bias simplemente desplaza el resultado.

No representa ningún error.

---

# ¿Por qué las neuronas necesitan bias?

Imaginemos una neurona que intenta aprender la siguiente función:

```
Precio = 4200 × superficie + 150000
```

Los pesos pueden aprender el valor **4200**.

Pero ¿cómo aprende el **150000**?

Precisamente mediante el bias.

Sin él, muchas funciones reales serían imposibles de representar correctamente.

---

# Visualización

Sin bias

```text
y

|
|      /
|     /
|    /
|___/____________ x
```

La recta siempre pasa por el origen.

---

Con bias

```text
y

|
|    /
|   /
|__/
|
+---------------- x
```

Ahora puede comenzar desde cualquier posición.

---

# ¿Quién aprende el bias?

Durante el entrenamiento de una red neuronal se ajustan simultáneamente:

* todos los pesos
* todos los bias

Ambos son parámetros entrenables.

No existe diferencia en el proceso de optimización.

---

# ¿Por qué ambos conceptos reciben el mismo nombre?

La palabra inglesa **bias** puede traducirse como:

* inclinación
* desplazamiento
* tendencia

En Machine Learning clásico hace referencia a la **tendencia del modelo a simplificar**.

En redes neuronales hace referencia al **desplazamiento de la función matemática**.

El origen lingüístico es el mismo.

El significado técnico no.

---

# Comparación

| Sesgo del modelo                                | Bias de una neurona                                                   |
| ----------------------------------------------- | --------------------------------------------------------------------- |
| Describe el comportamiento del modelo completo. | Es un parámetro interno de una neurona.                               |
| Se relaciona con el subajuste (Underfitting).   | Se suma a la combinación lineal de entradas y pesos.                  |
| Un alto sesgo produce errores sistemáticos.     | Permite desplazar la función aprendida.                               |
| No es un número almacenado dentro del modelo.   | Sí es un valor numérico aprendido durante el entrenamiento.           |
| Se analiza junto con la varianza.               | Se optimiza junto con los pesos mediante algoritmos de entrenamiento. |

---

# Resumen conceptual

## Sesgo del modelo

Pregunta que responde:

> ¿El modelo es demasiado simple para aprender el problema?

Si la respuesta es sí, existe un **alto sesgo**.

---

## Bias de la neurona

Pregunta que responde:

> ¿Necesita la neurona desplazar la función para representar correctamente los datos?

Si la respuesta es sí, aprenderá un bias adecuado.

---

## Conclusión

> Aprender esta diferencia entre 'sesgos' es un avance conceptual para comprender los diferentes ámbitos en los que trabaja la IA.
