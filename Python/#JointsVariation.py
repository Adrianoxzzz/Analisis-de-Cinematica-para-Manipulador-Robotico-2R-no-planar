#JointsVariation
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd
import numpy as np

# Cargar los datos desde archivos CSV
data1 = pd.read_csv('data1.csv', header=None)
data2 = pd.read_csv('data2.csv', header=None)

# Agregar encabezados a las columnas
data1.columns = ['X', 'Y', 'Z', 'K1']
data2.columns = ['X', 'Y', 'Z', 'K2']
data1['K2'] = data2['K2']
df = pd.DataFrame(data1)

# Crear Train-Test
df_train, df_test = train_test_split(df, test_size=0.3)
X_train = df_train[['X', 'Y', 'Z', 'K2']].values
y_train = df_train['K1'].values
X_test = df_test[['X', 'Y', 'Z', 'K2']].values
y_test = df_test['K1'].values

# Normalización de los datos
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Crear el modelo de MLPRegressor
mlp = MLPRegressor(hidden_layer_sizes=(64, 64), activation='relu', solver='adam', alpha=0.001, learning_rate_init=0.01, max_iter=200)

# Entrenar el modelo
mlp.fit(X_train_scaled, y_train)

# Función de cinemática inversa para un robot 2R
def inverse_kinematics(x, y, z):
    sin_theta2 = -(z - 16.5) / 9
    cos_theta2 = np.sqrt(1 - sin_theta2 ** 2)
    k2 = np.arctan2(sin_theta2, cos_theta2)
    train_data = np.array([[x, y, z, k2]])
    k1 = mlp.predict(train_data)
    return k1[0], k2

# Generar múltiples trayectorias aleatorias
num_trajectories = 10
trajectories_k1 = []
trajectories_k2 = []

# Rango de coordenadas aleatorias para las posiciones del efector final
x_range = (-10, 7.5)
y_range = (-4, 8)
z_range = (18, 24)

# Generar y almacenar las rotaciones de las articulaciones
for _ in range(num_trajectories):
    initial_position = np.random.uniform([x_range[0], y_range[0], z_range[0]], [x_range[1], y_range[1], z_range[1]])
    target_position = np.random.uniform([x_range[0], y_range[0], z_range[0]], [x_range[1], y_range[1], z_range[1]])
    
    initial_k1, initial_k2 = inverse_kinematics(*initial_position)
    target_k1, target_k2 = inverse_kinematics(*target_position)
    
    # Generar trayectoria de los ángulos
    num_points = 100
    k1_trajectory = np.linspace(initial_k1, target_k1, num_points)
    k2_trajectory = np.linspace(initial_k2, target_k2, num_points)
    
    trajectories_k1.append(k1_trajectory)
    trajectories_k2.append(k2_trajectory)

# Crear figura y subplots
fig, axs = plt.subplots(2, 1, figsize=(12, 12))

# Graficar las variaciones de K1
for k1_trajectory in trajectories_k1:
    axs[0].plot(k1_trajectory, color='blue', linewidth=2)
axs[0].set_xlabel('Punto en la trayectoria')
axs[0].set_ylabel('K1 (radianes)')
axs[0].set_title('Variaciones de K1 en las trayectorias')
axs[0].grid(True)

# Graficar las variaciones de K2
for k2_trajectory in trajectories_k2:
    axs[1].plot(k2_trajectory, color='green', linewidth=2)
axs[1].set_xlabel('Punto en la trayectoria')
axs[1].set_ylabel('K2 (radianes)')
axs[1].set_title('Variaciones de K2 en las trayectorias')
axs[1].grid(True)

# Ajustar el layout para que no se solapen los subplots
plt.tight_layout()
plt.show()
