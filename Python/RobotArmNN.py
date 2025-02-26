import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Cargar los datos desde archivos CSV
data1 = pd.read_csv('data1.csv')
data2 = pd.read_csv('data2.csv')

# Agregar encabezados a las columnas
data1.columns = ['X', 'Y', 'Z', 'K1']
data2.columns = ['X', 'Y', 'Z', 'K2']


# Crear el scaler
scaler = MinMaxScaler()

# Normalizar los datos del primer dataset
data1_normalized = scaler.fit_transform(data1[['X', 'Y', 'Z', 'K1']])
data1_normalized = pd.DataFrame(data1_normalized, columns=['X', 'Y', 'Z', 'K1'])

# Normalizar los datos del segundo dataset
data2_normalized = scaler.fit_transform(data2[['X', 'Y', 'Z', 'K2']])
data2_normalized = pd.DataFrame(data2_normalized, columns=['X', 'Y', 'Z', 'K2'])

# Mostrar los primeros registros de los datasets normalizados
print(data1_normalized.head())
print(data2_normalized.head())

# Si deseas exportar los datasets normalizados a archivos CSV
data1_normalized.to_csv('data1_normalized.csv', index=False)
data2_normalized.to_csv('data2_normalized.csv', index=False)
