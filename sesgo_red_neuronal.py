import numpy as np

# Función ReLU
def relu(x):
    return np.maximum(0, x)

X = np.array([80, 3])
W = np.array([5000, 30000])
b = 100000

z = np.dot(X, W) + b

salida = relu(z)

print("Combinación lineal :", z)
print("Salida ReLU         :", salida)