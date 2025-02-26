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

# Asegurarse de que los valores de K2 estén en el rango de 0 a 2π
df['K2'] = df['K2'] % (2 * np.pi)

# Crear un DataFrame con 100 valores aleatorios
df_sample = df.sample(n=100, random_state=42).reset_index(drop=True)

# Crear Train-Test
df_train, df_test = train_test_split(df, test_size=0.3, random_state=42)
X_train = df_train[['X', 'Y', 'Z', 'K1']].values
y_train = df_train['K2'].values
X_test = df_test[['X', 'Y', 'Z', 'K1']].values
y_test = df_test['K2'].values
x_sample = df_sample[['X', 'Y', 'Z', 'K1']].values
y_sample = df_sample['K2'].values

# Normalización de los datos
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
x_sample_scaled = scaler.transform(x_sample)

# Crear el modelo de MLPRegressor
mlp = MLPRegressor(hidden_layer_sizes=(64, 64), activation='relu', solver='adam', alpha=0.001, learning_rate_init=0.01, max_iter=200, random_state=42)

# Entrenar el modelo
mlp.fit(X_train_scaled, y_train)

# Evaluar el modelo
y_test_pred = mlp.predict(X_test_scaled)
mse_test = mean_squared_error(y_test, y_test_pred)
r2_test = r2_score(y_test, y_test_pred)
print(f"Test Mean Squared Error (MSE): {mse_test}")
print(f"Test R2 Score: {r2_test}")

# Predecir los valores de K2 utilizando la red neuronal para el DataFrame de muestra
y_sample_pred = mlp.predict(x_sample_scaled)
mse_sample = mean_squared_error(y_sample, y_sample_pred)
r2_sample = r2_score(y_sample, y_sample_pred)
print(f"Sample Mean Squared Error (MSE): {mse_sample}")
print(f"Sample R2 Score: {r2_sample}")

# Mostrar el valor real y el valor predicho con información adicional
print(f"Valor Real de K2 (primer valor de la muestra): {y_sample[0]}")
print(f"Valor Predicho de K2 (primer valor de la muestra): {y_sample_pred[0]}")
print(f"Valores de X, Y, Z, K1 (primer valor de la muestra): {x_sample[0]}")

# Crear la figura y el subplot para los valores reales vs predichos
fig, ax = plt.subplots(figsize=(12, 6))

# Graficar valores reales y predichos de K2 para la muestra de 100 valores
ax.plot(y_sample, label='Valores Reales de K1', color='blue', linestyle='-', marker='o')
ax.plot(y_sample_pred, label='Valores Predichos de K1', color='orange', linestyle='--', marker='x')

# Ajustes de etiquetas y título
ax.set_xlabel('Índice de Muestra')
ax.set_ylabel('K1 (radianes)')
ax.set_title('Valores Predichos vs. Valores Reales de K1')

# Añadir grid a la gráfica
ax.grid(True)

# Colocar la leyenda fuera de la gráfica
ax.legend(loc='upper left', bbox_to_anchor=(1, 1))

# Mostrar la gráfica
plt.tight_layout()
plt.show()
