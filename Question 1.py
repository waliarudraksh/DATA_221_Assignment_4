# Q1 — Dataset Exploration and Understanding (5 points)
# A correct understanding of the dataset is essential before applying any machine learning model.
# Using the provided dataset:
# • Construct the feature matrix X and target vector y.
# • Report the shape of X and y.
# • Report the number of samples belonging to each class.
# In Python comments, provide a brief discussion addressing:
# • whether the dataset is balanced or imbalanced, and
# • why class balance is an important consideration for classification models.from sklearn.datasets import load_breast_cancer

from sklearn.datasets import load_breast_cancer
import numpy as np

# Load dataset
loadBreastCancerData = load_breast_cancer()

# Feature matrix X and target vector Y

# Tumor measurements
featureMatX = loadBreastCancerData.data
# Malignant (0) or Benign (1)
targetVectorY = loadBreastCancerData.target

# The shape of X and Y
print(f"Shape of X: {featureMatX.shape}")
print(f"Shape of Y: {targetVectorY.shape}")

# Report number of samples belonging to each class
# Index 0 is malignant, index 1 is benign
malignant_count = np.sum(targetVectorY == 0)
benign_count = np.sum(targetVectorY == 1)

print(f"Malignant cases: {malignant_count}")
print(f"Benign cases: {benign_count}")

# The dataset is imbalanced. There are more benign cases than malignant cases.

# Class balance is an important consideration because imbalanced datasets can bias a model
# toward the majority class. A model could achieve high overall accuracy by
# predicting benign most of the time, while failing to identify malignant cases.
# In a medical context, missing a malignant diagnosis is more dangerous than a False Positive
# making it important to ensure the model learns the characteristics of the minority class.