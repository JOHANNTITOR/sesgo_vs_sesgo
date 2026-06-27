import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error

# ======================================================
# 1. Generación de datos
# ======================================================

np.random.seed(10)

X = np.linspace(0,10,100).reshape(-1,1)

# Relación NO lineal
y = X[:,0]**2 + np.random.normal(0,5,100)

# ======================================================
# 2. Modelo con ALTO SESGO
# ======================================================

modelo_lineal = LinearRegression()

modelo_lineal.fit(X,y)

pred_lineal = modelo_lineal.predict(X)

mse_lineal = mean_squared_error(y,pred_lineal)

# ======================================================
# 3. Modelo mucho más flexible
# ======================================================

modelo_polinomial = make_pipeline(
    PolynomialFeatures(2),
    LinearRegression()
)

modelo_polinomial.fit(X,y)

pred_poly = modelo_polinomial.predict(X)

mse_poly = mean_squared_error(y,pred_poly)

# ======================================================
# 4. Resultados
# ======================================================

print("Error modelo lineal :", mse_lineal)
print("Error modelo polinómico :", mse_poly)

# ======================================================
# 5. Gráfico
# ======================================================

plt.figure(figsize=(10,6))

plt.scatter(X,y,label="Datos reales")

plt.plot(
    X,
    pred_lineal,
    linewidth=3,
    label="Modelo lineal (ALTO SESGO)"
)

plt.plot(
    X,
    pred_poly,
    linewidth=3,
    label="Modelo polinómico"
)

plt.legend()

plt.xlabel("Superficie")
plt.ylabel("Precio")

plt.title("Ejemplo de Sesgo (Bias) en Aprendizaje Supervisado")

plt.show()