import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from statsmodels.tsa.arima.model import ARIMA
from keras.models import Sequential
from keras.layers import Dense, SimpleRNN

# ─────────────────────────────────────────
# Paso 1: Cargar y preprocesar el dataset
# ─────────────────────────────────────────
df = pd.read_csv('City_Types.csv')  # Cambia por el nombre real de tu archivo

# Convertir Date a datetime y usar como índice
df['Date'] = pd.to_datetime(df['Date'])
df = df.set_index('Date')

# Seleccionar solo la columna SO2
ts = df['SO2']
print("Serie de tiempo SO2:")
print(ts.head(10))

# Graficar la serie original
plt.figure(figsize=(12, 4))
plt.plot(ts, color='blue')
plt.title('Serie de Tiempo - SO2')
plt.xlabel('Fecha')
plt.ylabel('SO2')
plt.grid(True)
plt.show()

# ─────────────────────────────────────────
# Paso 2: División entrenamiento / prueba
# ─────────────────────────────────────────
train_data, test_data = train_test_split(ts, test_size=0.2, shuffle=False)
print(f"Entrenamiento: {len(train_data)} registros")
print(f"Prueba: {len(test_data)} registros")

# ─────────────────────────────────────────
# Paso 3: Modelo ARIMA
# ─────────────────────────────────────────
print("\n--- Entrenando modelo ARIMA ---")
model_arima = ARIMA(train_data, order=(5, 1, 0))
model_fit = model_arima.fit()

# Pronóstico
forecast_arima = model_fit.forecast(steps=len(test_data))

# Métricas ARIMA
mae_arima = mean_absolute_error(test_data, forecast_arima)
mse_arima = np.mean((test_data.values - forecast_arima) ** 2)
print(f"ARIMA - MAE: {mae_arima:.4f}")
print(f"ARIMA - MSE: {mse_arima:.4f}")

# Gráfica ARIMA
plt.figure(figsize=(12, 5))
plt.plot(train_data, label='Entrenamiento', color='blue')
plt.plot(test_data, label='Datos Reales', color='green')
plt.plot(test_data.index, forecast_arima, label='Pronóstico ARIMA', color='red')
plt.title('Pronóstico SO2 con ARIMA')
plt.xlabel('Fecha')
plt.ylabel('SO2')
plt.legend()
plt.grid(True)
plt.show()

# ─────────────────────────────────────────
# Paso 4: Preparación de datos para RNN
# ─────────────────────────────────────────
def create_dataset(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)

seq_length = 24  # 24 horas de contexto

train_values = train_data.values
test_values = test_data.values

X_train, y_train = create_dataset(train_values, seq_length)
X_test, y_test = create_dataset(test_values, seq_length)

print(f"\nForma X_train: {X_train.shape}")
print(f"Forma X_test: {X_test.shape}")

# ─────────────────────────────────────────
# Paso 5: Construcción del modelo RNN
# ─────────────────────────────────────────
model_rnn = Sequential()
model_rnn.add(SimpleRNN(32, activation='relu', input_shape=(seq_length, 1)))
model_rnn.add(Dense(1))
model_rnn.compile(optimizer='adam', loss='mse')
model_rnn.summary()

# ─────────────────────────────────────────
# Paso 6: Entrenamiento RNN
# ─────────────────────────────────────────
print("\n--- Entrenando modelo RNN ---")
history = model_rnn.fit(X_train, y_train, epochs=50, verbose=1)

# Historial de entrenamiento
pd.DataFrame(history.history).plot(grid=True)
plt.title('Historial de Entrenamiento RNN')
plt.xlabel('Épocas')
plt.ylabel('Pérdida (MSE)')
plt.show()

# ─────────────────────────────────────────
# Paso 7: Evaluación RNN
# ─────────────────────────────────────────
evaluacion = model_rnn.evaluate(X_test, y_test)
print(f"\nRNN - Pérdida (MSE) en prueba: {evaluacion:.4f}")

y_pred_rnn = model_rnn.predict(X_test)

mae_rnn = mean_absolute_error(y_test, y_pred_rnn)
mse_rnn = np.mean((y_test - y_pred_rnn.flatten()) ** 2)
print(f"RNN - MAE: {mae_rnn:.4f}")
print(f"RNN - MSE: {mse_rnn:.4f}")

# ─────────────────────────────────────────
# Paso 8: Gráfica comparativa RNN
# ─────────────────────────────────────────
plt.figure(figsize=(12, 5))
plt.plot(y_test, label='Valores Reales', color='green')
plt.plot(y_pred_rnn, label='Predicción RNN', color='red')
plt.title('Comparación SO2: Reales vs Predicción RNN')
plt.xlabel('Muestras')
plt.ylabel('SO2')
plt.legend()
plt.grid(True)
plt.show()

# ─────────────────────────────────────────
# Paso 9: Resumen de métricas
# ─────────────────────────────────────────
print("\n========== RESUMEN DE MÉTRICAS ==========")
print(f"ARIMA  → MAE: {mae_arima:.4f} | MSE: {mse_arima:.4f}")
print(f"RNN    → MAE: {mae_rnn:.4f} | MSE: {mse_rnn:.4f}")
print("=========================================")