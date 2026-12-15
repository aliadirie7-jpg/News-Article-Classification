
import re
import pandas as pd
import os


def clean_text(text):
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def preprocess_dataset(input_path, output_path):

    df = pd.read_csv(input_path)

    # Combine title and description
    df["Text"] = (
        df["Title"].fillna("") + " " +
        df["Description"].fillna("")
    )

    # Clean text
    df["Cleaned_Text"] = df["Text"].apply(clean_text)

    # Keep required columns
    df = df[["Class Index", "Cleaned_Text"]]

    # Save cleaned dataset
    df.to_csv(output_path, index=False)

    print(f"Saved: {output_path}")
    print("Shape:", df.shape)


if __name__ == "__main__":

    os.makedirs("dataset", exist_ok=True)

    # Process training data
    preprocess_dataset(
        "dataset/train.csv",
        "dataset/cleaned_train.csv"
    )

    # Process testing data
    preprocess_dataset(
        "dataset/test.csv",
        "dataset/cleaned_test.csv"
    )

    print("\nAll preprocessing completed successfully!")
