import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Longitudes de los eslabones
L1 = 16.5
L2 = 5
L3 = 9

# Parámetros DH en el orden: theta, d, a, alpha
DH = [
    [0, L1, 0, 0],
    [np.pi / 2, 0, 0, -np.pi / 2],
    [0, L2, L3, 0]
]

# Función de cinemática directa para un robot 2R
def forward_kinematics(theta1, theta2):
    x = L3 * np.cos(theta1) * np.cos(theta2) - L2 * np.sin(theta1)
    y = L2 * np.cos(theta1) + L3 * np.cos(theta2) * np.sin(theta1)
    z = L1 + L3 * np.sin(theta2)
    return x, y, z

# Generar múltiples trayectorias aleatorias
num_trajectories = 10
trajectories = []

# Rango de ángulos aleatorios para las articulaciones
theta1_range = (0, np.pi)
theta2_range = (0, np.pi)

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

# Crear la figura y el eje 3D
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Graficar la superficie del espacio de trabajo
ax.plot_surface(X, Y, Z, color='gray', alpha=0.3)  # Color gris con mayor transparencia

# Graficar las trayectorias en rojo intenso
for traj in trajectories:
    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color='red', linewidth=2)
    ax.scatter(traj[0, 0], traj[0, 1], traj[0, 2], c='black', marker='o')  # Punto inicial
    ax.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2], c='red', marker='x')  # Punto final

# Ajustes de etiquetas y título
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('Trayectorias Aleatorias del Efector Final del Robot 2R')
ax.set_xlim(-12, 9)
ax.set_ylim(-7, 11)
ax.set_zlim(14, 28)

# Quitar la leyenda para que no se vea abarrotada
ax.legend().remove()

# Ajustar el diseño
plt.tight_layout()
plt.show()
