
import pandas as pd
import os

# Dataset paths
TRAIN_PATH = "dataset/train.csv"
TEST_PATH = "dataset/test.csv"

# Check whether files exist
if not os.path.exists(TRAIN_PATH) or not os.path.exists(TEST_PATH):
    raise FileNotFoundError("Dataset files were not found!")

# Load datasets
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

# Display dataset information
print("TRAINING DATA")
print("Shape:", train_df.shape)
print(train_df.head())

print("\nTESTING DATA")
print("Shape:", test_df.shape)
print(test_df.head())

print("\nColumn names:", train_df.columns.tolist())
print("Missing values in training data:\n", train_df.isnull().sum())
print("Missing values in testing data:\n", test_df.isnull().sum())