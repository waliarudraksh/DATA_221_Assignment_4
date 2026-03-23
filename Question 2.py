# Q2 — Decision Tree Model Using Entropy (10 points)
# Decision trees aim to reduce uncertainty in the target variable by selecting splits that maximize
# information gain.
# Using an 80/20 train–test split with stratification:
# • Train a Decision Tree classifier using entropy as the splitting criterion.
# • Report the training accuracy and test accuracy of the model.
# In Python comments, explain:
# • what entropy represents in the context of decision trees, and
# • whether the observed results suggest overfitting or good generalization.

from sklearn.datasets import load_breast_cancer

# Load dataset
loadBreastCancerData = load_breast_cancer()

# Define X and Y
featureMatX = loadBreastCancerData.data
targetVectorY = loadBreastCancerData.target

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# 80/20 train_test_split with stratification
X_train, X_test, y_train, y_test = train_test_split(
    featureMatX, targetVectorY,
    test_size=0.2,
    stratify=targetVectorY,
    random_state=42
)

# Train Decision Tree using entropy
decisionTreeModel = DecisionTreeClassifier(
    criterion='entropy',
    random_state=42
)

decisionTreeModel.fit(X_train, y_train)

# Predictions
y_train_pred = decisionTreeModel.predict(X_train)
y_test_pred = decisionTreeModel.predict(X_test)

# Accuracy
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f"Training Accuracy: {train_accuracy}")
print(f"Test Accuracy: {test_accuracy}")

# Entropy is a measure of uncertainty or randomness in the dataset.
# In decision trees, entropy is used to determine how mixed the classes are in a node.
# A node with only one class has low entropy, while a node with mixed classes
# has high entropy. The model selects splits that reduce entropy the most.

# If the training accuracy is very high but the test accuracy is lower, this suggests
# overfitting. This means the model has learned the training data too well
# and does not generalize well to new data.

# If both training and test accuracy are similar and high, then the model is
# generalizing well to unseen data.