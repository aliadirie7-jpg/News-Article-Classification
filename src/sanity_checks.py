
import joblib
import pandas as pd

# Load trained Linear SVM model and its TF-IDF vectorizer
model = joblib.load("models/linear_svm.pkl")
tfidf = joblib.load("models/linear_svm_tfidf.pkl")

# News categories
category_names = {
    1: "World",
    2: "Sports",
    3: "Business",
    4: "Sci/Tech"
}

# Three new manually written news articles
new_articles = [
    "The president met foreign leaders to discuss international peace and security.",
    
    "The football team won the championship after scoring three goals in the final match.",
    
    "Scientists developed a new artificial intelligence system to improve computer technology."
]

# Convert text into TF-IDF features
articles_tfidf = tfidf.transform(new_articles)

# Predict categories
predictions = model.predict(articles_tfidf)

# Display predictions
print("SANITY CHECK RESULTS")

for i, (article, prediction) in enumerate(
    zip(new_articles, predictions), start=1
):
    print("\n------------------------------")
    print(f"Test {i}")
    print("Article:", article)
    print("Predicted Category:", category_names[prediction])

# Save results
results_df = pd.DataFrame({
    "Article": new_articles,
    "Predicted_Category": [
        category_names[prediction] for prediction in predictions
    ]
})

results_df.to_csv(
    "results/sanity_check_results.csv",
    index=False
)

print("\nSanity check results saved successfully!")
