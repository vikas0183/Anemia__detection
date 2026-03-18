import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load dataset
df = pd.read_csv("anemia.csv")

# Preprocessing
print("Null values:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())

df = df.drop_duplicates()

# Convert Gender to numeric
df["Gender"] = df["Gender"].map({"m": 1, "f": 0})

# Fill missing values
df = df.fillna(df.mean(numeric_only=True))

print("\nCleaned Data:")
print(df.head())

# Features and target
X = df[["Gender", "Age", "Hb", "RBC", "PCV", "MCV", "MCH", "MCHC"]]
y = df["Decision_Class"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Function to evaluate simple models
def evaluate_model(name, y_test, y_pred):
    print(f"\n{name} Results")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1 Score:", f1_score(y_test, y_pred))


# -------------------------
# Logistic Regression
# -------------------------
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
y_pred_log = log_model.predict(X_test)
evaluate_model("Logistic Regression", y_test, y_pred_log)


# -------------------------
# SVM
# -------------------------
svm_model = SVC()
svm_model.fit(X_train, y_train)
y_pred_svm = svm_model.predict(X_test)
evaluate_model("SVM", y_test, y_pred_svm)


# -------------------------
# Decision Tree
# -------------------------
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
y_pred_dt = dt_model.predict(X_test)
evaluate_model("Decision Tree", y_test, y_pred_dt)


# -------------------------
# Linear Regression
# -------------------------
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)
y_pred_lr = (y_pred_lr > 0.5).astype(int)
evaluate_model("Linear Regression", y_test, y_pred_lr)


# -------------------------
# Random Forest (Final Model)
# -------------------------
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

# Random Forest metrics
accuracy = accuracy_score(y_test, y_pred_rf)
precision = precision_score(y_test, y_pred_rf)
recall = recall_score(y_test, y_pred_rf)
f1 = f1_score(y_test, y_pred_rf)

print("\nRandom Forest (Final Model) Results")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

# Classification report
report = classification_report(y_test, y_pred_rf, output_dict=True)
report_df = pd.DataFrame(report).transpose()
print("\nClassification Report:")
print(report_df)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_rf)
cm_df = pd.DataFrame(
    cm,
    index=["Actual_0", "Actual_1"],
    columns=["Predicted_0", "Predicted_1"]
)
print("\nConfusion Matrix:")
print(cm_df)

# Feature importance
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nFeature Importance:")
print(feature_importance)

# Save final Random Forest model
joblib.dump(rf_model, "anemia_rf_model.pkl")

# Save evaluation results
results = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
    "Value": [accuracy, precision, recall, f1]
})
results.to_csv("model_evaluation_results.csv", index=False)

# Save classification report
report_df.to_csv("classification_report.csv")

# Save confusion matrix
cm_df.to_csv("confusion_matrix.csv")

# Save feature importance
feature_importance.to_csv("feature_importance.csv", index=False)

print("\nRandom Forest model saved as anemia_rf_model.pkl")
print("All files saved successfully.")