
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Load datasets
train_df = pd.read_csv("dataset/cleaned_train.csv")
test_df = pd.read_csv("dataset/cleaned_test.csv")

# Separate text and labels
X_train = train_df["Cleaned_Text"]
y_train = train_df["Class Index"]

X_test = test_df["Cleaned_Text"]
y_test = test_df["Class Index"]

# TF-IDF Vectorization
tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Train Multinomial Naive Bayes
print("Training Multinomial Naive Bayes...")

model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Predictions
y_pred = model.predict(X_test_tfidf)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\nMultinomial Naive Bayes Results")
print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/naive_bayes.pkl")

print("\nNaive Bayes model saved successfully!")
