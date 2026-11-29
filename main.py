import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.ensemble import RandomForestClassifier

# Load the credit card dataset
data = pd.read_csv("dataset/creditcard.csv")

# Display dataset information

print("Dataset shape:", data.shape)

print("\nFirst five rows:")
print(data.head())

print("\nFraud and legitimate transactions:")
print(data["Class"].value_counts())



# Check missing values
print("\nMissing values in dataset:")
print(data.isnull().sum().sum())

# Check class distribution in percentage
print("\nClass distribution in percentage:")
print((data["Class"].value_counts(normalize=True) * 100).round(4))

# Display dataset information
print("\nDataset information:")
data.info()






# Step 5: Visualize transaction distribution

plt.figure(figsize=(7, 5))

sns.countplot(x="Class", data=data)

plt.title("Legitimate vs Fraudulent Transactions")
plt.xlabel("Transaction Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Number of Transactions")

plt.yscale("log")

plt.show()





# Separate input features and target
X = data.drop("Class", axis=1)
y = data["Class"]






# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)








# Feature scaling
scaler = StandardScaler()

X_train[["Time", "Amount"]] = scaler.fit_transform(
    X_train[["Time", "Amount"]]
)

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)









# Train Logistic Regression Model


lr_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

lr_model.fit(X_train, y_train)







# Predict on test data
y_pred_lr = lr_model.predict(X_test)

# Evaluate Logistic Regression
print("\nLogistic regression Model Evaluation")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print("Precision:", precision_score(y_test, y_pred_lr))
print("Recall:", recall_score(y_test, y_pred_lr))
print("F1 Score:", f1_score(y_test, y_pred_lr))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_lr))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_lr))





# Train Random Forest Model


rf_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)




# Predict using Random Forest
y_pred_rf = rf_model.predict(X_test)

# Evaluate Random Forest
print("\nRandom Forest Model Evaluation")

print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Precision:", precision_score(y_test, y_pred_rf))
print("Recall:", recall_score(y_test, y_pred_rf))
print("F1 Score:", f1_score(y_test, y_pred_rf))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))






# Plot Confusion Matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.heatmap(
    confusion_matrix(y_test, y_pred_lr),
    annot=True,
    fmt="d",
    cmap="Blues",
    ax=axes[0]
)

axes[0].set_title("Logistic Regression")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

sns.heatmap(
    confusion_matrix(y_test, y_pred_rf),
    annot=True,
    fmt="d",
    cmap="Greens",
    ax=axes[1]
)

axes[1].set_title("Random Forest")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")

plt.tight_layout()
plt.show()







# Model Performance Comparison Graph

metrics = {
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],

    "Logistic Regression": [
        accuracy_score(y_test, y_pred_lr) * 100,
        precision_score(y_test, y_pred_lr) * 100,
        recall_score(y_test, y_pred_lr) * 100,
        f1_score(y_test, y_pred_lr) * 100
    ],

    "Random Forest": [
        accuracy_score(y_test, y_pred_rf) * 100,
        precision_score(y_test, y_pred_rf) * 100,
        recall_score(y_test, y_pred_rf) * 100,
        f1_score(y_test, y_pred_rf) * 100
    ]
}

comparison = pd.DataFrame(metrics)
comparison.set_index("Metric").plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Logistic Regression vs Random Forest")
plt.ylabel("Score (%)")
plt.ylim(0, 105)
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()









# Save Trained Models and Scaler

joblib.dump(lr_model, "logistic_regression_model.pkl")
joblib.dump(rf_model, "random_forest_model.pkl")
joblib.dump(scaler, "scaler.pkl")






#          