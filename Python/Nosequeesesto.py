# %%
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report,confusion_matrix
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
import scipy.stats as stats
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score,mean_absolute_error
import seaborn as sns
import pandas as pd
import numpy as np

# %%
# Cargar los datos desde archivos CSV
data1 = pd.read_csv('data1.csv', header=None)
data2 = pd.read_csv('data2.csv', header=None)

# %%
# Agregar encabezados a las columnas
data1.columns = ['X', 'Y', 'Z', 'K1']
data2.columns = ['X', 'Y', 'Z', 'K2']

# %%
data1['K2'] = data2['K2']

# %%
print(data1)

# %%
df = pd.DataFrame(data1)


# %%


# %%
print(df)

# %%
# Mostrar los primeros registros de los datos
print(df.head())

# %%
sns.set()

# %%
df_train,df_test = train_test_split(df,test_size=0.3)


# %%
# Set de Entrenamiento
X_train = df_train[['X', 'Y', 'Z','K2']].values
y_train = df_train[['K1','K2']].values

# Set de Testing
X_test = df_test[['X', 'Y', 'Z','K2']].values
y_test = df_test[['K1','K2']].values

# Normalización de los datos
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Verificar las dimensiones de los sets de entrenamiento y prueba
print("Dimensiones de X_train:", X_train.shape)
print("Dimensiones de y_train:", y_train.shape)
print("Dimensiones de X_test:", X_test.shape)
print("Dimensiones de y_test:", y_test.shape)


# %%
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
mlp = MLPRegressor(hidden_layer_sizes=(32, 32), activation='relu', solver='adam', alpha=0.01, learning_rate_init=0.001, max_iter=10, warm_start=True)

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


# %%
# Graficar la pérdida por iteración
plt.figure(figsize=(10, 6))
plt.plot(callback.train_loss, label='Train Loss')
plt.plot(callback.test_loss, label='Test Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title('Loss por Iteración')
plt.ylim(0,0.03)
plt.legend()
plt.show()

# Graficar la precisión por iteración
plt.figure(figsize=(10, 6))
plt.plot(callback.train_accuracy, label='Train Accuracy (R2)')
plt.plot(callback.test_accuracy, label='Test Accuracy (R2)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (R2)')
plt.title('Accuracy por Iteración')
plt.ylim(0.96,1)
plt.legend()
plt.show()


# %%

# Graficar valores reales contra valores predichos para el conjunto de prueba
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred_test, color='blue', alpha=0.6, label='Predicciones')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--')  # Línea y = x
plt.xlabel('Valores Reales de K1')
plt.ylabel('Valores Predichos de K1')
plt.title('Valores Reales vs. Predichos para K1 (MLPRegressor)')
plt.legend()
plt.show()

# Graficar los residuales
residuals = y_test - y_pred_test
plt.figure(figsize=(10, 6))
plt.scatter(y_pred_test, residuals, color='orange', alpha=0.6, label='Residuales')
plt.axhline(y=0, color='red', linestyle='--')
plt.xlabel('Valores Predichos de K1')
plt.ylabel('Residuales')
plt.title('Gráfico de Residuales para K1')
plt.legend()
plt.show()



