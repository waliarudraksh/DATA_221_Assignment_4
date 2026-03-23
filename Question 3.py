# Q3 — Controlling Tree Complexity and Interpretability (10 points)
# Unconstrained decision trees can easily overfit training data.
# Modify the Decision Tree model by introducing at least one constraint (e.g., max depth, min samples split,
# or a similar parameter):
# • Train the constrained model and report training and test accuracy.
# • Display the top five most important features according to the model.
# In Python comments, briefly discuss:
# • how controlling model complexity affects overfitting, and
# • how feature importance contributes to the interpretability of decision trees.

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import numpy as np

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

# Constrained Decision Tree
constrainedDecisionTree = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=4,
    random_state=42
)

# Train model
constrainedDecisionTree.fit(featureMatX_train, targetVectorY_train)

# Training accuracy
train_preds = constrainedDecisionTree.predict(featureMatX_train)
train_accuracy = accuracy_score(targetVectorY_train, train_preds)

# Test accuracy
test_preds = constrainedDecisionTree.predict(featureMatX_test)
test_accuracy = accuracy_score(targetVectorY_test, test_preds)

print("Training Accuracy:", train_accuracy)
print("Test Accuracy:", test_accuracy)

# Feature importance
importances = constrainedDecisionTree.feature_importances_
feature_names = loadBreastCancerData.feature_names

# Get top 5 features
indices = np.argsort(importances)[::-1][:5]

print("\nTop 5 Most Important Features:")
for i in indices:
    print(f"{feature_names[i]}: {importances[i]}")

# Controlling model complexity helps reduce overfitting.
# A fully grown decision tree can memorize the training data, leading to very high
# training accuracy but lower test accuracy. By restricting the depth, the model
# becomes simpler and focuses on the most important patterns, improving generalization.

# Feature importance indicates how much each feature contributes to the model's decisions.
# Features with higher importance values have a greater impact on predictions.
# This improves interpretability, as we can identify which features are most relevant
# in determining whether a tumor is malignant or benign.