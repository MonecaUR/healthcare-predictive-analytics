import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


# Load dataset
data = pd.read_csv(r"C:\Users\ADMIN\Desktop\healthcare_disease_detection\diabetes.csv")

print(data.head())


# Input and output
X = data.drop("Outcome", axis=1)
y = data["Outcome"]


# Normalize data
scaler = StandardScaler()
X = scaler.fit_transform(X)


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)


# Prediction
y_pred = model.predict(X_test)


# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)


# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt="d")

plt.title("Disease Detection Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.savefig("confusion_matrix.png")

plt.show()


# Feature importance

importance = model.feature_importances_

plt.bar(X.columns if hasattr(X,'columns') else data.drop("Outcome",axis=1).columns,
        importance)

plt.xticks(rotation=45)

plt.title("Feature Importance")

plt.savefig("feature_importance.png")

plt.show()
