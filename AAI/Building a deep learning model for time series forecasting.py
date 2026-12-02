import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
data = np.array([10, 12, 15, 18, 20, 23, 25, 28, 30, 33])
X, y = [], []
for i in range(len(data)-3):
X.append(data[i:i+3])
y.append(data[i+3])
X = np.array(X).reshape(-1, 3, 1)
y = np.array(y)
model = tf.keras.Sequential([
tf.keras.layers.Input(shape=(3, 1)),
tf.keras.layers.LSTM(32),
tf.keras.layers.Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=100, verbose=0)
last = np.array([28, 30, 33]).reshape(1, 3, 1)
prediction = model.predict(last, verbose=0)
print("Predicted Next Value:", prediction[0][0])