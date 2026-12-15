
import pandas as pd
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

# Load datasets
train_df = pd.read_csv("dataset/cleaned_train.csv")
test_df = pd.read_csv("dataset/cleaned_test.csv")

X_train = train_df["Cleaned_Text"]
y_train = train_df["Class Index"]

X_test = test_df["Cleaned_Text"]
y_test = test_df["Class Index"]

# Category labels
category_names = {
    1: "World",
    2: "Sports",
    3: "Business",
    4: "Sci/Tech"
}

# TF-IDF
tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Train Linear SVM
print("Training Linear SVM for Error Analysis...")

model = LinearSVC()
model.fit(X_train_tfidf, y_train)

# Predictions
y_pred = model.predict(X_test_tfidf)

# Create results dataframe
error_df = pd.DataFrame({
    "Text": X_test,
    "Actual": y_test,
    "Predicted": y_pred
})

# Select misclassified examples
errors = error_df[
    error_df["Actual"] != error_df["Predicted"]
].copy()

errors["Actual_Category"] = errors["Actual"].map(category_names)
errors["Predicted_Category"] = errors["Predicted"].map(category_names)

# Select first 5 errors
five_errors = errors.head(5)

# Display results
print("\nFIVE MISCLASSIFIED NEWS ARTICLES")

for index, row in five_errors.iterrows():
    print("\n------------------------------")
    print("News:", row["Text"])
    print("Actual Category:", row["Actual_Category"])
    print("Predicted Category:", row["Predicted_Category"])

# Save errors
os.makedirs("results", exist_ok=True)

five_errors.to_csv(
    "results/error_analysis.csv",
    index=False
)

print("\nTotal misclassified articles:", len(errors))
print("Five error examples saved successfully!")
