 Time Series Forecasting using LSTM (Weather Prediction)

[Python](https://img.shields.io/badge/Python-3.8%2B-blue)
[TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
[LSTM](https://img.shields.io/badge/Deep_Learning-LSTM-purple)

A Time Series forecasting project that predicts future daily temperatures using Long Short-Term Memory (LSTM) networks. This model analyzes historical weather data to forecast future trends, demonstrating how Deep Learning handles sequential data.

 📌 Overview
Time Series forecasting is critical in economics, finance, and meteorology. This project implements a "Sliding Window" approach to feed past 60 days of data into an LSTM to predict the next day's temperature.

* **Dataset:** Daily Minimum Temperatures in Melbourne.
* **Model Type:** Sequential LSTM (Long Short-Term Memory).
* **Metric:** Mean Absolute Error (MAE).

 📂 Project Structure
```text
TimeSeries_Project/
├── daily-minimum-temperatures.csv  # Raw Dataset
├── main.py                         # Training & Forecasting script
├── forecast_plot.png               # Actual vs Predicted Graph
├── loss_plot.png                   # Training Loss Curve
└── README.md                       # Documentation
📊 Methodology
Preprocessing: * Normalization (MinMaxScaling 0-1) for faster LSTM convergence.

Sliding Window: Created sequences of 60 days (input) -> 1 day (output).

Architecture:

LSTM Layer 1: 50 units (Return Sequences = True).

Dropout: 0.2 (To prevent overfitting).

LSTM Layer 2: 50 units.

Dense Layer: Final neuron for scalar output.

📈 Results
Forecast vs Actual
The model captures the seasonal trends (summer peaks and winter troughs) effectively.

Model Loss (MSE)
The loss converges quickly, showing the LSTM learns the pattern within 25 epochs.

🚀 How to Run
Clone the repository:

Bash

git clone [https://github.com/Karanpahwa2005/weather-forecasting-lstm.git](https://github.com/Karanpahwa2005/weather-forecasting-lstm.git)
Install dependencies:

Bash

pip install -r requirements.txt
Run the script:

Bash

python main.py
Created by [Karan Pahwa]