# Q5 — Model Evaluation and Comparison (5 points)
# Different models may perform similarly in terms of accuracy, yet behave very differently in practice.
# For the constrained Decision Tree and the Neural Network:
# • Compute and display the confusion matrix for each model.
# In Python comments, provide a concise comparison addressing:
# • which model you would prefer for this task, and
# • one advantage and one limitation of each model.

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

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
decisionTreeModel = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=4,
    random_state=42
)

decisionTreeModel.fit(featureMatX_train, targetVectorY_train)
dt_predictions = decisionTreeModel.predict(featureMatX_test)

dt_conf_matrix = confusion_matrix(targetVectorY_test, dt_predictions)

print("Decision Tree Confusion Matrix:")
print(dt_conf_matrix)

# Neural Network
scaler = StandardScaler()
featureMatX_train_scaled = scaler.fit_transform(featureMatX_train)
featureMatX_test_scaled = scaler.transform(featureMatX_test)

neuralNetworkModel = MLPClassifier(
    hidden_layer_sizes=(16,),
    max_iter=500,
    random_state=42
)

neuralNetworkModel.fit(featureMatX_train_scaled, targetVectorY_train)
nn_predictions = neuralNetworkModel.predict(featureMatX_test_scaled)

nn_conf_matrix = confusion_matrix(targetVectorY_test, nn_predictions)

print("\nNeural Network Confusion Matrix:")
print(nn_conf_matrix)

# I would prefer the Decision Tree model for this task.
# In a medical setting, interpretability is important because doctors need to
# understand how predictions are made.

# Decision Tree:
# Advantage: Easy to interpret and visualize, making it suitable for medical decisions.
# Limitation: Can overfit the data if not constrained properly.

# Neural Network:
# Advantage: Can capture more complex patterns and relationships in the data.
# Limitation: Acts as a black box, making it difficult to interpret how decisions are made.