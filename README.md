# Automated News Article Classification Using NLP and Machine Learning

## Project Overview

This project develops an automated news article classification system using Natural Language Processing (NLP) and Machine Learning.

The system automatically classifies news articles into four categories:

- **World**
- **Sports**
- **Business**
- **Sci/Tech**

The project uses the AG News dataset and compares three machine learning algorithms to identify the best-performing model.

## Project Objectives

- Explore and understand the AG News dataset.
- Clean and preprocess news article text.
- Convert text into numerical features using TF-IDF.
- Train three machine learning classification models.
- Evaluate and compare model performance.
- Analyze classification errors.
- Test the selected model using new text samples.

## Dataset

**Dataset:** AG News Classification Dataset

| Dataset | Number of Articles |
|---|---:|
| Training | 120,000 |
| Testing | 7,600 |
| Total | 127,600 |

The dataset contains four balanced news categories.

Each article includes a title, description, and class label.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- TF-IDF
- Natural Language Processing
- Machine Learning

## Text Preprocessing

The following preprocessing techniques were applied:

- Convert text to lowercase.
- Remove URLs.
- Remove HTML tags.
- Remove extra whitespace.
- Combine article titles and descriptions.
- Preserve stopwords to retain contextual information, including negation.

## Machine Learning Models

Three classification algorithms were implemented:

1. Logistic Regression
2. Multinomial Naive Bayes
3. Linear Support Vector Machine (Linear SVM)

### Model Performance

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Linear SVM | **91.07%** | 91.06% | 91.07% | **91.05%** |
| Logistic Regression | 90.95% | 90.94% | 90.95% | 90.94% |
| Multinomial Naive Bayes | 88.75% | 88.71% | 88.75% | 88.71% |

**Best Model: Linear SVM**

Linear SVM achieved the highest overall performance and was selected as the final model.

## Error Analysis

The Linear SVM model misclassified 679 out of 7,600 testing articles.

Five incorrect predictions were examined to understand classification errors. Some Sci/Tech articles were confused with Business and Sports because of overlapping vocabulary and topics.

## Sanity Checks

Three manually written news articles were tested using the selected model.

| Article Topic | Expected Category | Prediction |
|---|---|---|
| International peace | World | World |
| Football championship | Sports | Sports |
| Artificial intelligence | Sci/Tech | Sci/Tech |

All three manually written examples were classified correctly.

## Project Structure

```text
News-Article-Classification/
│
├── dataset/
│   ├── train.csv
│   ├── test.csv
│   ├── cleaned_train.csv
│   └── cleaned_test.csv
│
├── notebooks/
│   └── exploration.ipynb
│
├── src/
│   ├── data_processing.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── train_naive_bayes.py
│   ├── train_svm.py
│   ├── model_comparison.py
│   ├── error_analysis.py
│   ├── sanity_checks.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│
├── results/
│   ├── model_comparison.csv
│   ├── error_analysis.csv
│   ├── sanity_check_results.csv
│   └── confusion matrix images
│
├── project_paper.md
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd News-Article-Classification
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the AG News dataset and place `train.csv` and `test.csv` inside the `dataset/` directory.

## Running the Project

Run preprocessing:

```bash
python src/preprocessing.py
```

Train Logistic Regression:

```bash
python src/train.py
```

Train Naive Bayes:

```bash
python src/train_naive_bayes.py
```

Train Linear SVM:

```bash
python src/train_svm.py
```

Compare models:

```bash
python src/model_comparison.py
```

Run error analysis:

```bash
python src/error_analysis.py
```

Run sanity checks:

```bash
python src/sanity_checks.py
```

## Conclusion

The project demonstrates how Natural Language Processing and Machine Learning can be used to automatically classify news articles.

Among the three evaluated algorithms, Linear SVM achieved the best performance with 91.07% accuracy and a weighted F1-score of 91.05%.

## Future Improvements

- Experiment with additional text representation techniques.
- Perform hyperparameter tuning.
- Explore deep learning approaches.
- Develop a web-based news classification application.

## Author

**Alia Ali Dirie**

Machine Learning | Natural Language Processing | Python

## Acknowledgements

AG News dataset was used for this project for educational and research purposes.