🧠 MNIST Handwritten Digit Classification with TensorFlow
This project demonstrates a simple yet effective neural network built using TensorFlow and Keras to classify handwritten digits from the MNIST dataset. It includes data preprocessing, model training, evaluation, and visualization of predictions.
📦 Dataset
MNIST: A classic dataset of 70,000 grayscale images of handwritten digits (0–9), each sized 28×28 pixels.

Automatically loaded via keras.datasets.mnist.
📦 Dataset
MNIST: A classic dataset of 70,000 grayscale images of handwritten digits (0–9), each sized 28×28 pixels.

Automatically loaded via keras.datasets.mnist.
⚙️ Training & Evaluation
Optimizer: Adam

Loss Function: Sparse Categorical Crossentropy

Metrics: Accuracy

Epochs: 5
📊 Visualization
Displays the first 5 test images with predicted and actual labels
🧪 Results
Achieves ~97–98% accuracy on the test set after just 5 epochs.

Demonstrates the power of simple feedforward networks for image classification tasks.
CODE:- import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras
(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
X_train_scaled = X_train/255.0
X_test_scaled = X_test/255.0
X_train_flattened = X_train_scaled.reshape(-1, 28*28)
X_test_flattened =  X_test_scaled.reshape(-1, 28*28)
model = keras.Sequential([
    keras.layers.Dense(128, activation  = 'relu', input_shape = (784,)), keras.layers.Dense(10, activation='softmax')
])
model.compile(optimizer = 'adam', loss = 'sparse_categorical_crossentropy', metrics = ['accuracy'])
model.fit(X_train_flattened,y_train, epochs = 5)
model.evaluate(X_test_flattened,y_test)
predictions = model.predict(X_test_flattened)
for i in range(5):
    plt.imshow(X_test[i], cmap = 'gray')
    plt.title(f"Predicted: {np.argmax(predictions[i])}, Actual: {y_test[i]}")
    plt.axis('off')
    plt.show()
