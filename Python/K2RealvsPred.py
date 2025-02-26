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

# Crear Train-Test
df_train, df_test = train_test_split(df, test_size=0.3)
X_train = df_train[['X', 'Y', 'Z', 'K1']].values
y_train = df_train['K2'].values
X_test = df_test[['X', 'Y', 'Z', 'K1']].values
y_test = df_test['K2'].values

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
mlp = MLPRegressor(hidden_layer_sizes=(64, 64), activation='relu', solver='adam', alpha=0.001, learning_rate_init=0.01, max_iter=10, warm_start=True)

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

# Crear figura y subplots para los epoch, loss y accuracy
fig, axs = plt.subplots(1, 2, figsize=(20, 6))

# Graficar la pérdida por iteración
axs[0].plot(callback.train_loss, label='Train Loss')
axs[0].plot(callback.test_loss, label='Test Loss')
axs[0].set_xlabel('Epoch')
axs[0].set_ylabel('Loss (MSE)')
axs[0].set_title('Loss por Epoch')
axs[0].set_ylim(0,1)
axs[0].legend()

# Graficar la precisión por iteración
axs[1].plot([x * 100 for x in callback.train_accuracy], label='Train Accuracy (R2)')
axs[1].plot([x * 100 for x in callback.test_accuracy], label='Test Accuracy (R2)')
axs[1].set_xlabel('Epoch')
axs[1].set_ylabel('Accuracy (%)')
axs[1].set_title('Accuracy por Epoch')
axs[1].set_ylim(0, 100)
axs[1].legend()


plt.tight_layout()
plt.show()

# Tomar una muestra de 100 valores de X, Y, Z, K1 para predecir K2
sample_indices = np.random.choice(len(X_test), size=100, replace=False)
X_sample = X_test[sample_indices]
y_sample_real = y_test[sample_indices]

# Predecir los valores de K2 utilizando la red neuronal
y_sample_pred = mlp.predict(X_sample)

# Crear la figura y el subplot para los valores reales vs predichos
fig, ax = plt.subplots(figsize=(12, 6))

# Graficar valores predichos vs. valores reales de K2
ax.plot(y_sample_real, label='Valores Reales de K1', color='blue')
ax.plot(y_sample_pred, label='Valores Predichos de K1', color='red', linestyle='--')

# Ajustes de etiquetas y título
ax.set_xlabel('Índice de Muestra')
ax.set_ylabel('K1 (radianes)')
ax.set_title('Valores Predichos vs. Valores Reales de K1')
ax.legend()

# Mostrar la gráfica
plt.tight_layout()
plt.show()
