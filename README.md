# Movie Review Sentiment Classifier

A Machine Learning project that classifies movie reviews as **Positive** or **Negative** using Natural Language Processing (NLP) and supervised learning algorithms.

## Project Overview

The Movie Review Sentiment Classifier analyses written movie reviews and predicts the sentiment expressed by the reviewer.

The project uses text preprocessing, TF-IDF feature extraction, and two machine learning algorithms to build and evaluate sentiment classification models.

## Objectives

- Understand and analyse movie review text data.
- Perform text cleaning and preprocessing.
- Extract meaningful textual features using TF-IDF.
- Build sentiment classification models.
- Compare model performance using evaluation metrics.
- Predict sentiment for new, user-provided movie reviews.

## Dataset

**IMDb Large Movie Review Dataset**

- 25,000 positive and 25,000 negative reviews in the original training data.
- 25,000 positive and 25,000 negative reviews in the original testing data.
- Binary sentiment labels:
  - `1` – Positive
  - `0` – Negative

After removing duplicate records and overlapping reviews between training and testing sets:

| Dataset | Records |
|---|---:|
| Training | 24,781 |
| Testing | 24,801 |
| Total | 49,582 |

The original dataset is not included in this repository. Download it separately before reproducing the complete notebook workflow.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- NLTK
- WordCloud
- IPyWidgets
- Joblib
- Google Colab

## Project Workflow

### 1. Data Collection and Preparation
- Loaded positive and negative movie reviews.
- Assigned numerical sentiment labels.
- Combined reviews into training and testing DataFrames.
- Checked missing values, empty reviews, and duplicate records.
- Removed duplicate and overlapping records.

### 2. Exploratory Data Analysis
- Analysed sentiment distribution.
- Examined review lengths and word counts.
- Identified frequently occurring words in positive and negative reviews.
- Generated word clouds and comparison visualizations.

### 3. Text Preprocessing
- Converted text to lowercase.
- Removed HTML tags and URLs.
- Expanded common negation contractions.
- Extracted alphabetic words.
- Removed stop words while preserving important negation words.

### 4. Feature Extraction
Used **TF-IDF (Term Frequency–Inverse Document Frequency)** to convert text into numerical features.

Configuration:
- Maximum features: 50,000
- N-grams: Unigrams and bigrams
- Minimum document frequency: 2
- Maximum document frequency: 0.95
- Sublinear term frequency: Enabled

The vectorizer was fitted only on training data and then used to transform testing data to prevent data leakage.

### 5. Model Building

Two machine learning algorithms were trained:

**Logistic Regression**
- Maximum iterations: 1,000
- Random state: 42

**Multinomial Naive Bayes**
- Smoothing parameter (alpha): 1.0

### 6. Model Evaluation

Both models were evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

## Model Performance

| Evaluation Metric | Logistic Regression | Multinomial Naive Bayes |
|---|---:|---:|
| Accuracy | 89.64% | 86.87% |
| Precision | 89.47% | 88.30% |
| Recall | 89.94% | 85.10% |
| F1-score | 89.70% | 86.67% |
| Training Time | 1.25 sec | 0.03 sec |

**Best Performing Model: Logistic Regression**

Logistic Regression achieved an accuracy of 89.64% and an F1-score of 89.70%, outperforming Multinomial Naive Bayes on the held-out test set.

Multinomial Naive Bayes trained faster, taking approximately 0.03 seconds.

## Interactive Sentiment Prediction

The project includes an interactive interface built using IPyWidgets.

Users can:
- Enter their own movie review.
- Select Logistic Regression or Multinomial Naive Bayes.
- Analyse the review.
- View the predicted sentiment and model confidence.

The prediction function also preprocesses new reviews and transforms them using the fitted TF-IDF vectorizer.

**Note:** The displayed confidence is the model's predicted-class probability and is not necessarily a calibrated probability.

## Repository Structure

```text
Movie_review_sentiment_classifier/
│
├── Movie_review_sentiment_classifier.ipynb
│
├── saved_models/
│   ├── logistic_regression_model.pkl
│   ├── naive_bayes_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── visualizations/
│   ├── review_word_count_distribution.png
│   ├── positive_top_words.png
│   ├── negative_top_words.png
│   ├── sentiment_distribution.png
│   ├── sentiment_wordcloud_comparison.png
│   ├── review_length_by_sentiment.png
│   ├── preprocessing_impact.png
│   ├── confusion_matrix_comparison.png
│   ├── model_performance_dashboard.png
│   └── model_training_time_comparison.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Movie_review_sentiment_classifier.git
```

### 2. Navigate to the project directory

```bash
cd Movie_review_sentiment_classifier
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Open the notebook

Open `Movie_review_sentiment_classifier.ipynb` using Google Colab or Jupyter Notebook.

Download and prepare the IMDb dataset separately before running the complete data preparation and training workflow.

The saved model files can be loaded using Joblib for prediction without retraining, provided the compatible preprocessing and vectorizer are used.

## Visualizations

The `visualizations/` directory contains charts generated during exploratory data analysis, preprocessing, and model evaluation.

## Key Learnings

- Text preprocessing and cleaning techniques.
- Exploratory data analysis for text datasets.
- TF-IDF feature extraction using unigrams and bigrams.
- Training supervised machine learning classification models.
- Evaluating models using classification metrics.
- Saving and reloading trained machine learning models.
- Building an interactive sentiment prediction interface.

## Conclusion

This project demonstrates how Natural Language Processing and machine learning can be used to classify movie reviews based on sentiment.

Among the two evaluated algorithms, Logistic Regression achieved the best overall performance with 89.64% test accuracy.

The project combines data preparation, text analysis, feature extraction, model development, evaluation, and interactive prediction into one complete workflow.

---

**Project:** Movie Review Sentiment Classifier  
**Domain:** Machine Learning | Natural Language Processing  
**Language:** Python