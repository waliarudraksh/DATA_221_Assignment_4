# Q6 — Convolutional Neural Network with Built-in Dataset (10 points)
# Convolutional Neural Networks (CNNs) are widely used for image classification because they can
# automatically learn spatial patterns from pixel data. In this question, you will train a basic CNN
# using a built-in TensorFlow dataset.
# Use the Fashion MNIST dataset available in TensorFlow.
# Tasks:
# • Load the Fashion MNIST dataset.
# • Normalize the pixel values to the range [0,1].
# • Reshape the images to include the channel dimension.
# • Build a CNN that includes at least:
# – one Conv2D layer,
# – one MaxPooling2D layer,
# – one Dense output layer.
# • Train the model for at least 15 epochs.
# • Report the test accuracy.
# In Python comments, briefly explain:
# • why CNNs are generally preferred over fully connected networks for image data, and
# • what the convolution layer is learning in this task.

from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# Load dataset
(featureMatX_train, targetVectorY_train), (featureMatX_test, targetVectorY_test) = fashion_mnist.load_data()

# Normalize pixel values to [0,1]
featureMatX_train = featureMatX_train / 255.0
featureMatX_test = featureMatX_test / 255.0

# Reshape to include channel dimension
featureMatX_train = featureMatX_train.reshape(-1, 28, 28, 1)
featureMatX_test = featureMatX_test.reshape(-1, 28, 28, 1)

# Build CNN model
cnnModel = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D(pool_size=(2,2)),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')  # 10 classes
])

# Compile model
cnnModel.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train model
cnnModel.fit(featureMatX_train, targetVectorY_train, epochs=15, batch_size=32)

# Evaluate on test data
test_loss, test_accuracy = cnnModel.evaluate(featureMatX_test, targetVectorY_test)

print("Test Accuracy:", test_accuracy)

# CNNs are generally preferred over fully connected networks for image data because they
# preserve spatial structure. They use local connections and shared weights,
# which reduces the number of parameters and allows the model to detect patterns
# such as edges, textures, and shapes in images.

# The convolution layer learns spatial features by applying kernels
# across the image. These filters detect important patterns such as edges,
# corners, and textures, which are then combined in deeper layers to recognize
# more complex objects like clothing items.