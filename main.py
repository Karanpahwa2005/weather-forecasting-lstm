import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# ==========================================
# 1. LOAD & CLEAN DATA
# ==========================================
print("Loading Data...")
# We use 'usecols' to grab the date and temp, and parse dates immediately
df = pd.read_csv('daily-minimum-temperatures-in-me.csv', on_bad_lines='skip')

# Rename columns to be safe
df.columns = ['Date', 'Temp']
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# Handle weird formatting (sometimes the dataset has '?' characters)
df['Temp'] = df['Temp'].astype(str).str.replace('?', '')
df['Temp'] = df['Temp'].astype(float)

print(df.head())
print(f"Total Days: {len(df)}")

# Plot raw data
plt.figure(figsize=(12, 6))
plt.plot(df.index, df['Temp'], label='Raw Data')
plt.title('Daily Minimum Temperatures (Melbourne)')
plt.xlabel('Date')
plt.ylabel('Temp (C)')
plt.legend()
plt.show()

# ==========================================
# 2. PREPROCESSING (Scaling & Windowing)
# ==========================================
# LSTMs are sensitive to scale. We normalize everything between 0 and 1.
scaler = MinMaxScaler(feature_range=(0, 1))
data_scaled = scaler.fit_transform(df.values)

def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length]) # Past 30 days
        y.append(data[i+seq_length])   # The next day (Target)
    return np.array(X), np.array(y)

SEQ_LENGTH = 60 # Look back 60 days to predict tomorrow
X, y = create_sequences(data_scaled, SEQ_LENGTH)

print(f"Input Shape: {X.shape}") # (Samples, 60, 1)

# Split into Train (80%) and Test (20%) - MUST be chronological!
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# ==========================================
# 3. BUILD LSTM MODEL
# ==========================================
model = Sequential([
    # LSTM Layer 1: Returns sequences so the next LSTM layer can read them
    LSTM(50, return_sequences=True, input_shape=(SEQ_LENGTH, 1)),
    Dropout(0.2),
    
    # LSTM Layer 2: Only returns the final result
    LSTM(50, return_sequences=False),
    Dropout(0.2),
    
    # Dense Output
    Dense(25),
    Dense(1) # Predicts 1 number (Temperature)
])

model.compile(optimizer='adam', loss='mean_squared_error')
model.summary()

# ==========================================
# 4. TRAIN
# ==========================================
print("\n--- Starting Training ---")
history = model.fit(X_train, y_train, 
                    batch_size=32, 
                    epochs=25, 
                    validation_data=(X_test, y_test))

model.save('weather_lstm.h5')

# ==========================================
# 5. EVALUATION & FORECAST
# ==========================================
# Predict
predictions = model.predict(X_test)

# Inverse Transform (Un-scale) to get real degrees Celsius back
predictions_real = scaler.inverse_transform(predictions)
y_test_real = scaler.inverse_transform(y_test)

# Calculate Error
rmse = np.sqrt(mean_squared_error(y_test_real, predictions_real))
mae = mean_absolute_error(y_test_real, predictions_real)
print(f"\nRoot Mean Squared Error (RMSE): {rmse:.2f} C")
print(f"Mean Absolute Error (MAE): {mae:.2f} C")

# Plot Results
plt.figure(figsize=(14, 6))

# We need to align the dates for the test set
train_dates = df.index[:train_size + SEQ_LENGTH]
test_dates = df.index[train_size + SEQ_LENGTH:]

plt.plot(test_dates, y_test_real, color='blue', label='Actual Temp')
plt.plot(test_dates, predictions_real, color='red', label='Predicted Temp')
plt.title(f'Weather Forecast LSTM (MAE: {mae:.2f} C)')
plt.xlabel('Date')
plt.ylabel('Temperature (C)')
plt.legend()
plt.savefig('forecast_plot.png')
plt.show()

# Save Loss Plot
plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss (MSE)')
plt.legend()
plt.savefig('loss_plot.png')