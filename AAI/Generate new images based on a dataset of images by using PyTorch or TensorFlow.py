import tensorflow as tf
import matplotlib.pyplot as plt
(x, _), _ = tf.keras.datasets.mnist.load_data()
x = x / 255.0
model = tf.keras.Sequential([
tf.keras.layers.Input(shape=(100,)),
tf.keras.layers.Dense(784, activation='sigmoid'),
tf.keras.layers.Reshape((28, 28))
])
noise = tf.random.normal((1, 100))
image = model(noise)
plt.imshow(image[0], cmap='gray')
plt.show()