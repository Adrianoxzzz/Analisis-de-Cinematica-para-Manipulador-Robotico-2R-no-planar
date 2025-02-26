#X: máximo = 9.0, mínimo = -10.29562807413041
#Y: máximo = 10.294435644891653, mínimo = -10.294435644891651
#Z: máximo = 25.498867149064875, mínimo = 16.5


import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
import pandas as pd
import numpy as np

# Parámetros del robot
l1 = 16.5  # Longitud del primer enlace
l2 = 5.0 
l3 = 9.0    # Longitud del segundo enlace

# Cargar los datos desde archivos CSV
data1 = pd.read_csv('data1.csv', header=None)
data2 = pd.read_csv('data2.csv', header=None)

# Agregar encabezados a las columnas
data1.columns = ['X', 'Y', 'Z', 'K1']
data2.columns = ['X', 'Y', 'Z', 'K2']

# Filtrar datos
data1['K2'] = data2['K2']

df = pd.DataFrame(data1)

# Crear Train-Test
df_train, df_test = train_test_split(df, test_size=0.3)

# Set de Entrenamiento
X_train = df_train[['X', 'Y', 'Z', 'K2']].values
y_train = df_train['K1'].values
# Set de Testing
X_test = df_test[['X', 'Y', 'Z', 'K2']].values
y_test = df_test['K1'].values

# Normalización de los datos
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

class CustomCallback:
    def __init__(self):
        self.train_loss = []
        self.test_loss = []
        self.train_accuracy = []
        self.test_accuracy = []

    def on_epoch_end(self, model, X_train, y_train, X_test, y_test, epoch):
        # Predicciones en entrenamiento y prueba
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calcular pérdida (MSE)
        train_loss = mean_squared_error(y_train, y_train_pred)
        test_loss = mean_squared_error(y_test, y_test_pred)
        
        # Calcular precisión (R2 Score)
        train_accuracy = r2_score(y_train, y_train_pred)
        test_accuracy = r2_score(y_test, y_test_pred)
        
        # Registrar los valores
        self.train_loss.append(train_loss)
        self.test_loss.append(test_loss)
        self.train_accuracy.append(train_accuracy)
        self.test_accuracy.append(test_accuracy)
        
        print(f"Epoch {epoch + 1} - Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, Train Accuracy: {train_accuracy:.4f}, Test Accuracy: {test_accuracy:.4f}")

# Crear el modelo de MLPRegressor
mlp = MLPRegressor(hidden_layer_sizes=(64, 64), activation='relu', solver='adam', alpha=0.001, learning_rate_init=0.01, max_iter=200, warm_start=True)

# Crear el callback personalizado
callback = CustomCallback()

# Entrenar el modelo por varias épocas
epochs = 200
for epoch in range(epochs):
    mlp.fit(X_train_scaled, y_train)
    callback.on_epoch_end(mlp, X_train_scaled, y_train, X_test_scaled, y_test, epoch)

# Realizar predicciones
y_pred_train = mlp.predict(X_train_scaled)
y_pred_test = mlp.predict(X_test_scaled)

# Evaluar el modelo
mse_train = mean_squared_error(y_train, y_pred_train)
r2_train = r2_score(y_train, y_pred_train)
mse_test = mean_squared_error(y_test, y_pred_test)
r2_test = r2_score(y_test, y_pred_test)

print(f'Mean Squared Error (Train): {mse_train}')
print(f'R-squared (Train): {r2_train}')
print(f'Mean Squared Error (Test): {mse_test}')
print(f'R-squared (Test): {r2_test}')

# Función de cinemática inversa para un robot 2R
def inverse_kinematics(x, y, z):
    sin_theta2 = -(z - l1) / l3
    cos_theta2 = np.sqrt(1 - sin_theta2 ** 2)
    k2 = np.arctan2(sin_theta2, cos_theta2)
    train_data = np.array([[x, y, z, k2]])
    k1 = mlp.predict(train_data)
    return np.array([k1[0], k2])

# Generar múltiples trayectorias
num_trajectories = 5
trajectories = []

initial_position = np.array([0.0, 0.0, 16.5])
target_position = np.array([5.0, 5.0, 20.0])

for i in range(num_trajectories):
    initial_angles = inverse_kinematics(initial_position[0], initial_position[1], initial_position[2])
    target_angles = inverse_kinematics(target_position[0], target_position[1], target_position[2])
    
    # Generar trayectoria lineal de los ángulos
    t = np.linspace(0, 1, 100)
    trajectory_angles = np.array([initial_angles + t_i * (target_angles - initial_angles) for t_i in t])
    
    # Calcular las posiciones de la trayectoria
    trajectory_positions = []
    for angles in trajectory_angles:
        theta1, theta2 = angles
        x1 = l1 * np.cos(theta1)
        y1 = l1 * np.sin(theta1)
        x2 = x1 + l2 * np.cos(theta1 + theta2)
        y2 = y1 + l2 * np.sin(theta1 + theta2)
        z = l1 + l3 * np.sin(theta2)
        trajectory_positions.append((x2, y2, z))
    
    trajectory_positions = np.array(trajectory_positions)
    trajectories.append(trajectory_positions)
    
    # Actualizar la posición inicial para la siguiente trayectoria
    initial_position = target_position
    target_position = np.random.uniform(low=[-10.0, -4.0, 18.0], high=[7.5, 8.0, 24.0])

# Graficar las trayectorias
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

colors = ['r', 'g', 'b', 'c', 'm']
for i, traj in enumerate(trajectories):
    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], colors[i % len(colors)], label=f'Trayectoria {i+1}')
    ax.scatter(traj[0, 0], traj[0, 1], traj[0, 2], c='k', marker='o')  # Punto inicial
    ax.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2], c='k', marker='x')  # Punto final

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('Trayectorias del Robot')
ax.legend()
plt.show()
