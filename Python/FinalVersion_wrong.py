# %%
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report,confusion_matrix
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
import scipy.stats as stats
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, LeakyReLU
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras import backend as K
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import seaborn as sns
import pandas as pd
import numpy as np

# %%
# Definir una métrica personalizada de precisión para un problema de regresión
def custom_accuracy(y_true, y_pred):
    diff = K.abs(y_true - y_pred)
    threshold = 0.2  # Umbral del 10%
    correct_preds = K.less_equal(diff, threshold)
    return K.mean(K.cast(correct_preds, tf.float32))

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
# Normalizar los datos
scaler = MinMaxScaler()
df[['X', 'Y', 'Z', 'K1', 'K2']] = scaler.fit_transform(df[['X', 'Y', 'Z', 'K1', 'K2']])

# %%
print(df)

# %%
# Mostrar los primeros registros de los datos
print(df.head())

# %%
sns.set()

# %%
df_train,df_test = train_test_split(df,test_size=0.15)


# %%
# Set de Entrenamiento
X_train = df_train[['X', 'Y', 'Z']].values
y_train = df_train[['K1', 'K2']].values

# Set de Testing
X_test = df_test[['X', 'Y', 'Z']].values
y_test = df_test[['K1', 'K2']].values

# Verificar las dimensiones de los sets de entrenamiento y prueba
print("Dimensiones de X_train:", X_train.shape)
print("Dimensiones de y_train:", y_train.shape)
print("Dimensiones de X_test:", X_test.shape)
print("Dimensiones de y_test:", y_test.shape)

# %%
# Crear el modelo de la red neuronal para K1
model = Sequential([
    Dense(32, input_shape=(X_train.shape[1],), activation='tanh'),  # Capa de entrada con 64 neuronas
    Dense(64, activation='relu'),  # Capa oculta con 32 neuronas
    Dense(32,activation= 'relu'),
    Dense(2, activation='linear')  # Capa de salida con 2 neuronas para regresión
])
#############Ajustes#############

# Callback para reducir la tasa de aprendizaje cuando la pérdida se estanca
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=10, min_lr=0.0001)
# Callback para detener el entrenamiento temprano cuando la pérdida de validación no mejora
early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)

# Compilar el modelo
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mean_squared_error', metrics=[custom_accuracy])

# Entrenar el modelo
history = model.fit(X_train, y_train, epochs=500, batch_size=32, validation_data=(X_test, y_test), callbacks=[reduce_lr])

# %%
# Evaluar el modelo en el conjunto de prueba
y_pred = model.predict(X_test)

# %%
print("Dimensiones de y_test:", y_test.shape)
print("Dimensiones de y_pred:", y_pred.shape)

# %%
# Crear la gráfica de la pérdida en cada epoch
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Pérdida de Entrenamiento')
plt.title('Pérdida en Cada Epoch')
plt.xlabel('Epoch')
plt.ylabel('Pérdida')
plt.ylim(0.025, 0.1)  # Ajustar la escala del eje Y
plt.legend()
plt.show()

# Crear la gráfica de la precisión en cada epoch (escala 0-100)
plt.figure(figsize=(10, 6))
plt.plot([x * 126 for x in history.history['custom_accuracy']], label='Precisión de Entrenamiento')
plt.title('Precisión en Cada Epoch')
plt.xlabel('Epoch')
plt.ylabel('Precisión (%)')
plt.legend()
plt.show()


# %%
# Evaluar el modelo en el conjunto de prueba
mse = mean_squared_error(y_test, y_pred, multioutput='uniform_average') * 100
mae = mean_absolute_error(y_test, y_pred, multioutput='uniform_average') * 100
r2 = r2_score(y_test, y_pred, multioutput='uniform_average') * 100

print(f'Mean Squared Error en el conjunto de prueba: {mse}')
print(f'Mean Absolute Error en el conjunto de prueba: {mae}')
print(f'R-squared en el conjunto de prueba: {r2}')

# Crear subplots para visualizar las métricas
fig, ax = plt.subplots(1, 3, figsize=(18, 6))

# Gráfico de MSE
sns.barplot(x=['MSE'], y=[mse], ax=ax[0])
ax[0].set_title("Mean Squared Error")
ax[0].set_ylabel("Valor")
ax[0].set_ylim(0, 100)

# Gráfico de MAE
sns.barplot(x=['MAE'], y=[mae], ax=ax[1])
ax[1].set_title("Mean Absolute Error")
ax[1].set_ylabel("Valor")
ax[1].set_ylim(0, 100)

# Gráfico de R-squared
sns.barplot(x=['R-squared'], y=[r2], ax=ax[2])
ax[2].set_title("R-squared")
ax[2].set_ylabel("Valor")
ax[2].set_ylim(0, 100)

# Ajustar el layout
plt.tight_layout()
plt.show()



# %%
# Calcular los residuales
residuals_1 = y_test - y_pred  # Asegurar que las dimensiones coincidan

# Graficar los residuales para K1
plt.figure(figsize=(10, 6))
plt.scatter(y_pred[:, 0], residuals_1[:, 0], label='K1', color='blue')
plt.axhline(y=0, color='r', linestyle='--')
plt.title('Gráfico de Residuales para K1')
plt.xlabel('Valores Predichos de K1')
plt.ylabel('Residuales de K1')
plt.legend()
plt.show()

# Graficar los residuales para K2
plt.figure(figsize=(10, 6))
plt.scatter(y_pred[:, 1], residuals_1[:, 1], label='K2', color='orange')
plt.axhline(y=0, color='r', linestyle='--')
plt.title('Gráfico de Residuales para K2')
plt.xlabel('Valores Predichos de K2')
plt.ylabel('Residuales de K2')
plt.legend()
plt.show()


# %%
# Seleccionar 400 valores aleatorios del DataFrame
sample_df = df.sample(n=400, random_state=42)

# Separar las características y los valores reales de K1 y K2
X_sample = sample_df[['X', 'Y', 'Z']].values
y_sample = sample_df[['K1', 'K2']].values

# Realizar la predicción con el modelo
y_pred_sample = model.predict(X_sample)

# Desnormalizar los valores reales y predichos
y_sample_desnormalized = scaler.inverse_transform(np.hstack((X_sample, y_sample)))[:, 3:]
y_pred_sample_desnormalized = scaler.inverse_transform(np.hstack((X_sample, y_pred_sample)))[:, 3:]

# Graficar valores reales contra valores predichos para K1
plt.figure(figsize=(10, 6))
plt.scatter(y_sample_desnormalized[:, 0], y_pred_sample_desnormalized[:, 0], color='blue', alpha=0.6, label='K1')
plt.plot([min(y_sample_desnormalized[:, 0]), max(y_sample_desnormalized[:, 0])], 
         [min(y_sample_desnormalized[:, 0]), max(y_sample_desnormalized[:, 0])], color='red', linestyle='--')  # Línea y = x
plt.xlabel('Valores Reales de K1')
plt.ylabel('Valores Predichos de K1')
plt.title('Valores Reales vs. Predichos para K1')
plt.legend()
plt.show()

# Graficar valores reales contra valores predichos para K2
plt.figure(figsize=(10, 6))
plt.scatter(y_sample_desnormalized[:, 1], y_pred_sample_desnormalized[:, 1], color='orange', alpha=0.6, label='K2')
plt.plot([min(y_sample_desnormalized[:, 1]), max(y_sample_desnormalized[:, 1])], 
         [min(y_sample_desnormalized[:, 1]), max(y_sample_desnormalized[:, 1])], color='red', linestyle='--')  # Línea y = x
plt.xlabel('Valores Reales de K2')
plt.ylabel('Valores Predichos de K2')
plt.title('Valores Reales vs. Predichos para K2')
plt.legend()
plt.show()

# %%
# Desnormalizar los valores reales y predichos
y_test_desnormalized = scaler.inverse_transform(np.hstack((X_test, y_test)))[:, 3:]
y_pred_desnormalized = scaler.inverse_transform(np.hstack((X_test, y_pred)))[:, 3:]

# Calcular los residuales desnormalizados
residuals_desnormalized = y_test_desnormalized - y_pred_desnormalized

# Q-Q Plot para K1
plt.figure(figsize=(10, 6))
stats.probplot(residuals_desnormalized[:, 0], dist="norm", plot=plt)
plt.title('Q-Q Plot de Residuales para K1 (Desnormalizados)')
plt.xlabel('Cuantiles Teóricos')
plt.ylabel('Cuantiles de Datos')
plt.show()

# Q-Q Plot para K2
plt.figure(figsize=(10, 6))
stats.probplot(residuals_desnormalized[:, 1], dist="norm", plot=plt)
plt.title('Q-Q Plot de Residuales para K2 (Desnormalizados)')
plt.xlabel('Cuantiles Teóricos')
plt.ylabel('Cuantiles de Datos')
plt.show()



# %%
# Calcular la matriz de correlación
correlation_matrix = df.corr()

# Graficar la matriz de correlación
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Matriz de Correlación')

# %%
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import numpy as np

# Crear el modelo de Random Forest
rf_model_k1 = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model_k2 = RandomForestRegressor(n_estimators=100, random_state=42)

# Entrenar el modelo
rf_model_k1.fit(X_train, y_train[:, 0])  # Entrena para K1
rf_model_k2.fit(X_train, y_train[:, 1])  # Entrena para K2

# Realizar predicciones
y_pred_rf_k1 = rf_model_k1.predict(X_test)
y_pred_rf_k2 = rf_model_k2.predict(X_test)

# Evaluar el modelo para K1
mse_k1 = mean_squared_error(y_test[:, 0], y_pred_rf_k1)
mae_k1 = mean_absolute_error(y_test[:, 0], y_pred_rf_k1)
r2_k1 = r2_score(y_test[:, 0], y_pred_rf_k1)

print(f'Mean Squared Error para K1: {mse_k1}')
print(f'Mean Absolute Error para K1: {mae_k1}')
print(f'R-squared para K1: {r2_k1}')

# Evaluar el modelo para K2
mse_k2 = mean_squared_error(y_test[:, 1], y_pred_rf_k2)
mae_k2 = mean_absolute_error(y_test[:, 1], y_pred_rf_k2)
r2_k2 = r2_score(y_test[:, 1], y_pred_rf_k2)

print(f'Mean Squared Error para K2: {mse_k2}')
print(f'Mean Absolute Error para K2: {mae_k2}')
print(f'R-squared para K2: {r2_k2}')

# Graficar valores reales contra valores predichos para K1
plt.figure(figsize=(10, 6))
plt.scatter(y_test[:, 0], y_pred_rf_k1, color='blue', alpha=0.6, label='K1')
plt.plot([min(y_test[:, 0]), max(y_test[:, 0])], [min(y_test[:, 0]), max(y_test[:, 0])], color='red', linestyle='--')  # Línea y = x
plt.xlabel('Valores Reales de K1')
plt.ylabel('Valores Predichos de K1')
plt.title('Valores Reales vs. Predichos para K1 (Random Forest)')
plt.legend()
plt.show()

# Graficar valores reales contra valores predichos para K2
plt.figure(figsize=(10, 6))
plt.scatter(y_test[:, 1], y_pred_rf_k2, color='orange', alpha=0.6, label='K2')
plt.plot([min(y_test[:, 1]), max(y_test[:, 1])], [min(y_test[:, 1]), max(y_test[:, 1])], color='red', linestyle='--')  # Línea y = x
plt.xlabel('Valores Reales de K2')
plt.ylabel('Valores Predichos de K2')
plt.title('Valores Reales vs. Predichos para K2 (Random Forest)')
plt.legend()
plt.show()

# Calcular los residuales para K1 y K2
residuals_rf_k1 = y_test[:, 0] - y_pred_rf_k1
residuals_rf_k2 = y_test[:, 1] - y_pred_rf_k2

# Graficar los residuales para K1
plt.figure(figsize=(10, 6))
plt.scatter(y_pred_rf_k1, residuals_rf_k1, label='K1', color='blue')
plt.axhline(y=0, color='r', linestyle='--')
plt.title('Gráfico de Residuales para K1')
plt.xlabel('Valores Predichos de K1')
plt.ylabel('Residuales de K1')
plt.legend()
plt.show()

# Graficar los residuales para K2
plt.figure(figsize=(10, 6))
plt.scatter(y_pred_rf_k2, residuals_rf_k2, label='K2', color='orange')
plt.axhline(y=0, color='r', linestyle='--')
plt.title('Gráfico de Residuales para K2')
plt.xlabel('Valores Predichos de K2')
plt.ylabel('Residuales de K2')
plt.legend()
plt.show()


# %%
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestRegressor

# Definir el rango de hiperparámetros a buscar
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'bootstrap': [True, False]
}

# Crear el modelo de Random Forest
rf = RandomForestRegressor(random_state=42)

# Búsqueda de hiperparámetros
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, n_jobs=-1, verbose=2)
grid_search.fit(X_train, y_train[:, 0])  # Ajustar solo para K1

# Mejor modelo encontrado
best_rf = grid_search.best_estimator_

# Realizar predicciones con el mejor modelo
y_pred_rf_k1_best = best_rf.predict(X_test)

# Evaluar el modelo para K1
mse_k1_best = mean_squared_error(y_test[:, 0], y_pred_rf_k1_best)
mae_k1_best = mean_absolute_error(y_test[:, 0], y_pred_rf_k1_best)
r2_k1_best = r2_score(y_test[:, 0], y_pred_rf_k1_best)

print(f'Mean Squared Error para K1 (Best): {mse_k1_best}')
print(f'Mean Absolute Error para K1 (Best): {mae_k1_best}')
print(f'R-squared para K1 (Best): {r2_k1_best}')

# Graficar valores reales contra valores predichos para K1 con el mejor modelo
plt.figure(figsize=(10, 6))
plt.scatter(y_test[:, 0], y_pred_rf_k1_best, color='blue', alpha=0.6, label='K1 (Best)')
plt.plot([min(y_test[:, 0]), max(y_test[:, 0])], [min(y_test[:, 0]), max(y_test[:, 0])], color='red', linestyle='--')
plt.xlabel('Valores Reales de K1')
plt.ylabel('Valores Predichos de K1')
plt.title('Valores Reales vs. Predichos para K1 (Random Forest - Best)')
plt.legend()
plt.show()


# %%



