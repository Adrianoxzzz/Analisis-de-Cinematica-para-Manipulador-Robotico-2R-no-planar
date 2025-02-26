import numpy as np

# Longitudes dadas
l1 = 16.5
l2 = 5
l3 = 9

# Rango de K1 y K2
K1 = np.linspace(0, np.pi, 100)
K2 = np.linspace(0, np.pi, 100)

# Crear una malla para K1 y K2
K1, K2 = np.meshgrid(K1, K2)

# Calcular coordenadas X, Y y Z
X = l3 * np.cos(K1) * np.cos(K2) - l2 * np.sin(K1)
Y = l2 * np.cos(K1) + l3 * np.cos(K2) * np.sin(K1)
Z = l1 + l3 * np.sin(K2)

# Encontrar valores máximos y mínimos
X_max = np.max(X)
X_min = np.min(X)
Y_max = np.max(Y)
Y_min = np.min(Y)
Z_max = np.max(Z)
Z_min = np.min(Z)

print(f'X: máximo = {X_max}, mínimo = {X_min}')
print(f'Y: máximo = {Y_max}, mínimo = {Y_min}')
print(f'Z: máximo = {Z_max}, mínimo = {Z_min}')
