# Q4 — Neural Network for Binary Classification (10 points)
# Neural networks approach learning differently, relying on optimization rather than rule-based split-ting.
# Using the same training and testing data:
# • Standardize the input features.
# • Train a neural network with at least one hidden layer and a sigmoid output unit.
# • Report training accuracy and test accuracy.
# In Python comments, explain:
# • why feature scaling is necessary for neural networks, and
# • what an epoch represents during neural network training.

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Load dataset
loadBreastCancerData = load_breast_cancer()

# Features and target
featureMatX = loadBreastCancerData.data
targetVectorY = loadBreastCancerData.target

# Train_test_split with stratification
featureMatX_train, featureMatX_test, targetVectorY_train, targetVectorY_test = train_test_split(
    featureMatX,
    targetVectorY,
    test_size=0.20,
    stratify=targetVectorY,
    random_state=42
)

# Standardize features
scaler = StandardScaler()
featureMatX_train_scaled = scaler.fit_transform(featureMatX_train)
featureMatX_test_scaled = scaler.transform(featureMatX_test)

# Neural Network, 1 hidden layer, sigmoid output via logistic activation
neuralNetworkModel = MLPClassifier(
    hidden_layer_sizes=(16,),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42
)

# Train model
neuralNetworkModel.fit(featureMatX_train_scaled, targetVectorY_train)

# Training accuracy
train_preds = neuralNetworkModel.predict(featureMatX_train_scaled)
train_accuracy = accuracy_score(targetVectorY_train, train_preds)

# Test accuracy
test_preds = neuralNetworkModel.predict(featureMatX_test_scaled)
test_accuracy = accuracy_score(targetVectorY_test, test_preds)

# Print results
print("Training Accuracy:", train_accuracy)
print("Test Accuracy:", test_accuracy)

# Feature scaling is necessary for neural networks because they rely on gradient based optimization.
# If features are on very different scales, the model may converge slowly or get stuck,
# since larger valued features dominate the gradient updates. Standardization ensures all
# features contribute more equally to learning.

# An epoch represents one complete pass through the entire training dataset during training.
# In each epoch, the model updates its weights based on all training samples.
# Multiple epochs allow the model to gradually improve its performance.