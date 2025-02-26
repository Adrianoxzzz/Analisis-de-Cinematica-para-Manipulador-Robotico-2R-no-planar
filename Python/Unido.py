import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd

# Longitudes de los eslabones (definidas globalmente)
L1 = 16.5
L2 = 5
L3 = 9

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
    sin_theta2 = -(z - L1) / L3
    cos_theta2 = np.sqrt(1 - sin_theta2 ** 2)
    k2 = np.arctan2(sin_theta2, cos_theta2)
    train_data = np.array([[x, y, z, k2]])
    k1 = mlp.predict(train_data)
    return k1[0], k2

# Función de cinemática directa para un robot 2R
def forward_kinematics(theta1, theta2):
    x = L3 * np.cos(theta1) * np.cos(theta2) - L2 * np.sin(theta1)
    y = L2 * np.cos(theta1) + L3 * np.cos(theta2) * np.sin(theta1)
    z = L1 + L3 * np.sin(theta2)
    return x, y, z

# Generar múltiples trayectorias aleatorias
num_trajectories = 10
trajectories = []
trajectories_k1 = []
trajectories_k2 = []

# Rango de coordenadas aleatorias para las posiciones del efector final
x_range = (-10, 7.5)
y_range = (-4, 8)
z_range = (18, 24)

# Generar y almacenar trayectorias y rotaciones de las articulaciones
# Ángulos iniciales de la primera trayectoria
initial_angles = np.random.uniform(theta1_range[0], theta1_range[1], size=2)
initial_position = forward_kinematics(initial_angles[0], initial_angles[1])

for i in range(num_trajectories):
    # Ángulos deseados aleatorios
    target_angles = np.random.uniform(theta1_range[0], theta1_range[1], size=2)
    
    # Generar trayectoria de los ángulos
    num_points = 100
    qt = np.linspace(initial_angles, target_angles, num_points)
    
    # Calcular las posiciones de la trayectoria usando FK
    trajectory_positions = np.array([forward_kinematics(theta[0], theta[1]) for theta in qt])
    trajectories.append(trajectory_positions)
    
    # Actualizar la posición inicial para la siguiente trayectoria
    initial_angles = target_angles

# Crear una malla de puntos para visualizar el espacio de trabajo
theta1_range = np.linspace(0, np.pi, 100)
theta2_range = np.linspace(0, np.pi, 100)
theta1, theta2 = np.meshgrid(theta1_range, theta2_range)

# Calcular las posiciones X, Y, Z para todos los valores de theta1 y theta2
X, Y, Z = forward_kinematics(theta1, theta2)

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
    
    # Calcular las posiciones de la trayectoria usando FK
    trajectory_positions = np.array([forward_kinematics(k1, k2) for k1, k2 in zip(k1_trajectory, k2_trajectory)])
    trajectories.append(trajectory_positions)

# Crear figura y subplots
fig = plt.figure(figsize=(18, 12))

# Subplot 1: Trayectorias del efector final
ax1 = fig.add_subplot(221, projection='3d')
ax1.set_title('Trayectorias Aleatorias del Efector Final del Robot 2R')
ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.set_zlabel('Z')
ax1.set_xlim(-12, 9)
ax1.set_ylim(-7, 11)
ax1.set_zlim(14, 28)

# Graficar la superficie del espacio de trabajo
ax1.plot_surface(X, Y, Z, color='gray', alpha=0.3)  # Color gris con mayor transparencia

for traj in trajectories:
    ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2], color='red', linewidth=2)
    ax1.scatter(traj[0, 0], traj[0, 1], traj[0, 2], c='black', marker='o')  # Punto inicial
    ax1.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2], c='red', marker='x')  # Punto final

# Subplot 2: Variaciones de K1
ax2 = fig.add_subplot(222)
ax2.set_title('Variaciones de K1 en las Trayectorias')
ax2.set_xlabel('Punto en la Trayectoria')
ax2.set_ylabel('K1 (radianes)')
for k1_trajectory in trajectories_k1:
    ax2.plot(k1_trajectory, color='blue', linewidth=2)
ax2.grid(True)

# Subplot 3: Variaciones de K2
ax3 = fig.add_subplot(223)
ax3.set_title('Variaciones de K2 en las Trayectorias')
ax3.set_xlabel('Punto en la Trayectoria')
ax3.set_ylabel('K2 (radianes)')
for k2_trajectory in trajectories_k2:
    ax3.plot(k2_trajectory, color='green', linewidth=2)
ax3.grid(True)

# Ajustar el layout para que no se solapen los subplots
plt.tight_layout()
plt.show()
