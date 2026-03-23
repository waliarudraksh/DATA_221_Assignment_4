# Q7 — CNN Error Analysis and Misclassification Study (10 points)
# In practical machine learning systems, analyzing model errors is just as important as reporting
# accuracy.
# Using your trained CNN from Question 6:
# Tasks:
# • Generate predictions on the test set.
# • Compute and display the confusion matrix.
# • Identify and visualize at least three misclassified images.
# • For each displayed image, clearly show:
# – the true label,
# – the predicted label.
# In Python comments, briefly discuss:
# • one pattern you observe in the misclassifications, and
# • one realistic method to improve the CNN performance.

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

# Rebuild CNN model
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

# Train
cnnModel.fit(featureMatX_train, targetVectorY_train, epochs=15, batch_size=32)

# CNN Error Analysis
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# Class labels for Fashion MNIST
class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# Predictions
predictions = cnnModel.predict(featureMatX_test)
predicted_labels = np.argmax(predictions, axis=1)

# Confusion Matrix
conf_matrix = confusion_matrix(targetVectorY_test, predicted_labels)

print("Confusion Matrix:")
print(conf_matrix)

# Misclassified Images
misclassified_indices = np.where(predicted_labels != targetVectorY_test)[0]

# Display at least 3 misclassified images
plt.figure(figsize=(10, 4))

for i in range(3):
    index = misclassified_indices[i]

    plt.subplot(1, 3, i + 1)
    plt.imshow(featureMatX_test[index].reshape(28, 28), cmap='gray')
    plt.title(f"True: {class_names[targetVectorY_test[index]]}\nPred: {class_names[predicted_labels[index]]}")
    plt.axis('off')

plt.show()

# One pattern observed in the misclassifications is that visually similar clothing
# items are often confused, such as shirts vs T-shirts or coats vs pullovers.
# This happens because these categories share similar shapes and textures.

# One realistic way to improve the CNN performance is to add more convolutional layers
# or increase the number of filters, allowing the model to learn more detailed features.
# Another approach could be data augmentation to improve generalization.