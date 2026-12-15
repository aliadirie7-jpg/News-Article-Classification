
import os
import joblib

# Project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Model paths
MODEL_PATH = os.path.join(BASE_DIR, "models", "linear_svm.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "linear_svm_tfidf.pkl")

# Load model and vectorizer
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

# Category labels
categories = {
    1: "World",
    2: "Sports",
    3: "Business",
    4: "Sci/Tech"
}

def predict_news(text):
    # Convert text into TF-IDF features
    text_vector = vectorizer.transform([text])

    # Predict category
    prediction = model.predict(text_vector)[0]

    return categories[prediction]


if __name__ == "__main__":
    print("\nNEWS ARTICLE CLASSIFIER")
    print("=" * 40)

    article = input("Enter a news article: ")

    if article.strip():
        result = predict_news(article)
        print(f"\nPredicted Category: {result}")
    else:
        print("Please enter a valid news article.")
