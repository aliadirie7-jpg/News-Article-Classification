
import os
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# File paths
TEST_PATH = os.path.join(BASE_DIR, "dataset", "cleaned_test.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "linear_svm.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "linear_svm_tfidf.pkl")

# Load test dataset
df = pd.read_csv(TEST_PATH)

X_test = df["Cleaned_Text"]
y_test = df["Class Index"]

# Load trained model and TF-IDF vectorizer
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

# Transform test text
X_test_tfidf = vectorizer.transform(X_test)

# Make predictions
y_pred = model.predict(X_test_tfidf)

# Evaluate model
print("\nLINEAR SVM MODEL EVALUATION")
print("=" * 45)

print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["World", "Sports", "Business", "Sci/Tech"]
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
