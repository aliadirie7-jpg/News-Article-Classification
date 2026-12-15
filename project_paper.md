# Automated News Article Classification Using Natural Language Processing and Machine Learning

## Abstract

This project focuses on developing an automated news article classification system using Natural Language Processing (NLP) and Machine Learning techniques. The system classifies news articles into four categories: World, Sports, Business, and Sci/Tech. The AG News dataset was used, containing 120,000 training articles and 7,600 testing articles. Text preprocessing and TF-IDF vectorization were applied before training three machine learning algorithms: Logistic Regression, Multinomial Naive Bayes, and Linear Support Vector Machine (SVM). The experimental results showed that Linear SVM achieved the best performance, with 91.07% accuracy and a weighted F1-score of 91.05%.

## 1. Introduction

### 1.1 Background

The rapid growth of digital news platforms has resulted in a large amount of textual information being published every day. Organizing news articles manually can be time-consuming and inefficient.

Natural Language Processing provides techniques that enable computers to understand and process human language. Machine Learning algorithms can use these techniques to automatically classify text into predefined categories.

### 1.2 Problem Statement

The increasing volume of online news articles creates challenges in organizing and categorizing information. Manual classification requires time and effort, making automated news classification an important application of NLP.

### 1.3 Project Objectives

The main objectives are:

- To explore and prepare a news article dataset.
- To apply text cleaning and preprocessing techniques.
- To transform text into numerical representations using TF-IDF.
- To train and evaluate three machine learning models.
- To compare model performance and select the best model.
- To analyze classification errors and test predictions on new articles.

## 2. Dataset and Preprocessing

### 2.1 Dataset Description

The project uses the AG News dataset, which contains news articles belonging to four categories:

| Class | Category |
|---|---|
| 1 | World |
| 2 | Sports |
| 3 | Business |
| 4 | Sci/Tech |

The dataset contains 120,000 training articles and 7,600 testing articles. Each article includes a title, description, and class label.

The training dataset contains 30,000 articles per category, making the training classes balanced.

### 2.2 Exploratory Data Analysis

Exploratory Data Analysis (EDA) was performed to understand the dataset structure and distribution.

The training dataset contains 120,000 records and three original columns: Class Index, Title, and Description. No missing values were found in the training or testing datasets.

The average combined article text length was approximately 236 characters, with a minimum of 17 and a maximum of 1,012 characters.

### 2.3 Text Preprocessing

The title and description were combined into a single text field.

The following preprocessing operations were applied:

- Converting text to lowercase.
- Removing URLs.
- Removing HTML tags.
- Removing unnecessary whitespace.
- Combining titles and descriptions into one text representation.

Stopwords were not removed to preserve potentially important contextual information, including negation words.

After preprocessing, the training dataset contained 120,000 records and the testing dataset contained 7,600 records.

### 2.4 TF-IDF Vectorization

Term Frequency-Inverse Document Frequency (TF-IDF) was used to convert textual data into numerical feature representations.

The vectorizer was configured with a maximum of 10,000 features and an n-gram range of (1, 2), allowing it to capture individual words and two-word combinations.

## 3. Methodology

Three machine learning algorithms were implemented and evaluated.

### 3.1 Logistic Regression

Logistic Regression was used as a supervised classification algorithm to predict the category of each news article.

### 3.2 Multinomial Naive Bayes

Multinomial Naive Bayes was selected because it is commonly used for text classification tasks and works with non-negative feature representations such as TF-IDF.

### 3.3 Linear Support Vector Machine

Linear SVM was used to classify news articles by learning decision boundaries between the four categories.

### 3.4 Model Evaluation

All three models were evaluated using the same training and testing datasets and the same TF-IDF configuration.

The following evaluation metrics were used:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## 4. Results and Discussion

### 4.1 Model Comparison

The experimental results are presented below.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Linear SVM | 91.07% | 91.06% | 91.07% | 91.05% |
| Logistic Regression | 90.95% | 90.94% | 90.95% | 90.94% |
| Multinomial Naive Bayes | 88.75% | 88.71% | 88.75% | 88.71% |

Linear SVM achieved the best overall performance, with an accuracy of 91.07% and a weighted F1-score of 91.05%. Logistic Regression achieved a very similar accuracy of 90.95%, while Multinomial Naive Bayes achieved 88.75%. Therefore, Linear SVM was selected as the best-performing model.

### 4.2 Class-Level Performance

The Linear SVM classification report showed the following F1-scores:

| Category | F1-score |
|---|---:|
| World | 0.91 |
| Sports | 0.97 |
| Business | 0.87 |
| Sci/Tech | 0.89 |

The model performed best on Sports articles, while Business articles had the lowest F1-score.

## 5. Error Analysis

The Linear SVM model incorrectly classified 679 out of 7,600 testing articles.

Five misclassified examples were examined. The error analysis revealed that Linear SVM occasionally confused Sci/Tech articles with Business and Sports.

For example, an article about Google's IPO contains both technology and financial terminology. Similarly, an article about IBM hiring workers includes vocabulary associated with both technology and business.

These findings suggest that some news categories have overlapping textual features, which can make classification more difficult.

## 6. Sanity Checks

Three manually written news articles were used to test the selected Linear SVM model.

| Test Article Topic | Expected Category | Predicted Category |
|---|---|---|
| International peace and security | World | World |
| Football championship | Sports | Sports |
| Artificial intelligence | Sci/Tech | Sci/Tech |

The model correctly classified all three articles into their expected categories.

These sanity checks demonstrate that the trained model can make reasonable predictions on new text samples. However, three examples alone are not sufficient to establish generalization performance.

## 7. Limitations and Lessons Learned

Although the project achieved promising results, some limitations remain.

- The system was trained using English-language news articles.
- The model may struggle with articles containing overlapping topics.
- Only three manually written articles were used for sanity checking.
- The system has not yet been evaluated on news articles from different datasets or sources.

During this project, practical experience was gained in text preprocessing, feature extraction, machine learning model training, model evaluation, and error analysis.

## 8. Conclusion

This project successfully developed a machine learning-based news article classification system using Natural Language Processing techniques.

Three algorithms were trained and compared using the AG News dataset. Linear SVM achieved the best overall performance with 91.07% accuracy and a weighted F1-score of 91.05%.

The project demonstrates that TF-IDF combined with machine learning algorithms can effectively classify news articles into predefined categories.

Future improvements could include experimenting with additional feature extraction techniques, hyperparameter tuning, and more advanced NLP models to improve classification performance.

## 9. Tools and Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Natural Language Processing
- TF-IDF
- Machine Learning
