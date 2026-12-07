# Movie Review Sentiment Classifier
### An End-to-End Natural Language Processing and Machine Learning Project

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-F7931E?logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Domain-NLP-7952B3" />
  <img src="https://img.shields.io/badge/Models-2-0A7B83" />
  <img src="https://img.shields.io/badge/Logistic%20Regression-89.64%25%20Accuracy-success" />
  <img src="https://img.shields.io/badge/Logistic%20Regression-89.70%25%20F1-brightgreen" />
  <img src="https://img.shields.io/badge/Naive%20Bayes-86.87%25%20Accuracy-blue" />
  <img src="https://img.shields.io/badge/Naive%20Bayes-86.67%25%20F1-informational" />
  <img src="https://img.shields.io/badge/Visualizations-11-7952B3" />
  <img src="https://img.shields.io/badge/Status-Completed-brightgreen" />
</p>

<p align="center">
  <strong>Can a machine understand whether someone loved or disliked a movie?</strong>
  <br>
  Turning movie reviews into meaningful sentiment predictions using NLP and Machine Learning.
</p>

<p align="center">
  <a href="https://revtix.onrender.com"><strong>Try RevTix – Live Application</strong></a>
</p>

---

## Project Overview

Every movie review expresses an opinion. Some viewers appreciate the storyline, performances and direction, while others may find the same movie disappointing.

But can a machine learning model understand these opinions from written text?

The **Movie Review Sentiment Classifier** is an end-to-end Natural Language Processing (NLP) project that analyses movie reviews and classifies them into two sentiment categories:

- **Positive (1):** The review expresses a favourable opinion.
- **Negative (0):** The review expresses an unfavourable opinion.

The project uses the IMDb Large Movie Review Dataset, applies text preprocessing and TF-IDF feature extraction, and trains two supervised machine learning algorithms.

The trained models are evaluated on a held-out test dataset. An interactive prediction interface is also developed to analyse custom movie reviews.

The project includes **RevTix**, a Flask-based web application that allows users to analyse reviews, compare model predictions and understand which words influenced the sentiment classification.

## Project Snapshot

| Project Detail | Description |
|---|---|
| Project Name | Movie Review Sentiment Classifier |
| Domain | Natural Language Processing |
| Problem Type | Binary Text Classification |
| Dataset | IMDb Large Movie Review Dataset |
| Original Dataset Size | 50,000 reviews |
| Final Dataset Size | 49,582 reviews |
| Training Records | 24,781 |
| Testing Records | 24,801 |
| Feature Extraction | TF-IDF |
| Number of Features | 50,000 |
| Machine Learning Models | Logistic Regression, Multinomial Naive Bayes |
| Best Model | Logistic Regression |
| Best Test Accuracy | 89.64% |
| Best F1-score | 89.70% |
| Visualizations | 11 exported charts |
| Notebook Interface | IPyWidgets |
| Web Application | RevTix |
| Web Framework | Flask |
| Deployment | Render |

## Table of Contents

1. [Project Objectives](#1-project-objectives)
2. [Dataset Description](#2-dataset-description)
3. [Tools and Technologies](#3-tools-and-technologies)
4. [Project Workflow](#4-project-workflow)
5. [Data Preparation and Cleaning](#5-data-preparation-and-cleaning)
6. [Exploratory Data Analysis](#6-exploratory-data-analysis)
7. [Text Preprocessing](#7-text-preprocessing)
8. [TF-IDF Feature Extraction](#8-tf-idf-feature-extraction)
9. [Model Development](#9-model-development)
10. [Model Evaluation](#10-model-evaluation)
11. [Interactive Sentiment Prediction](#11-interactive-sentiment-prediction)
12. [RevTix – Web Application](#12-revtix--web-application)
13. [Saved Models](#13-saved-models)
14. [Project Structure](#14-project-structure)
15. [How to Run the Project](#15-how-to-run-the-project)
16. [Key Learnings](#16-key-learnings)
17. [Limitations and Future Improvements](#17-limitations-and-future-improvements)
18. [Conclusion](#18-conclusion)

---

## 1. Project Objectives

The main objectives of this project are:

- Understand and analyse a large collection of movie reviews.
- Explore the distribution of positive and negative sentiments.
- Identify patterns in review lengths and frequently occurring words.
- Perform text cleaning and preprocessing.
- Preserve important negation words during stop-word removal.
- Convert textual reviews into numerical features using TF-IDF.
- Build Logistic Regression and Multinomial Naive Bayes classifiers.
- Evaluate and compare both models using standard classification metrics.
- Develop an interactive interface for custom sentiment prediction.
- Save trained models and the fitted vectorizer for future inference.
- Develop a web application to make sentiment analysis accessible through a user-friendly interface.
- Provide model comparison and feature-level explanations for predictions.

## 2. Dataset Description

This project uses the **IMDb Large Movie Review Dataset**, introduced for binary sentiment classification research.

**Dataset source:** [IMDb Large Movie Review Dataset – Stanford AI Lab](https://ai.stanford.edu/~amaas/data/sentiment/)

### Dataset Characteristics

| Characteristic | Description |
|---|---|
| Original training reviews | 25,000 |
| Original testing reviews | 25,000 |
| Training positive reviews | 12,500 |
| Training negative reviews | 12,500 |
| Testing positive reviews | 12,500 |
| Testing negative reviews | 12,500 |
| Total original reviews | 50,000 |

### Target Variable

The sentiment column contains two classes:

| Label | Sentiment | Meaning |
|---|---|---|
| 0 | Negative | Unfavourable movie review |
| 1 | Positive | Favourable movie review |

### Final Dataset After Cleaning

Duplicate records and exact review overlaps between the original training and testing sets were removed.

| Dataset | Final Records |
|---|---:|
| Training | 24,781 |
| Testing | 24,801 |
| **Total** | **49,582** |

The cleaned datasets maintain a nearly balanced distribution of positive and negative reviews.

## 3. Tools and Technologies

| Tool / Library | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical operations |
| Pandas | Data manipulation and analysis |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | TF-IDF and machine learning |
| NLTK | Text preprocessing and stop words |
| WordCloud | Word frequency visualization |
| IPyWidgets | Interactive notebook prediction interface |
| Joblib | Saving and loading trained models |
| Google Colab | Notebook execution environment |
| Jupyter Notebook | Interactive development |
| Flask | Web application backend |
| HTML | Web page structure |
| CSS | Web page styling |
| JavaScript | Frontend interactions |
| Gunicorn | Production WSGI server |
| Render | Web application deployment |

## 4. Project Workflow

The complete project follows this sequence:

```text
IMDb Movie Review Dataset
          |
          v
     Data Loading
          |
          v
 Data Inspection and Cleaning
          |
          v
 Exploratory Data Analysis
          |
          v
    Text Preprocessing
          |
          v
    TF-IDF Vectorization
          |
          v
      Model Training
          |
          v
   +-----------------------+
   |                       |
   v                       v
Logistic Regression   Multinomial Naive Bayes
   |                       |
   +-----------+-----------+
               |
               v
        Model Evaluation
               |
               v
    Interactive Prediction
               |
               v
       Save Trained Models
               |
               v
       RevTix Web Application
               |
               v
       Deployment on Render
```

## 5. Data Preparation and Cleaning

Before performing text analysis, both training and testing datasets were inspected.

### Data Quality Checks

- Checked dataset dimensions and column names.
- Verified sentiment labels.
- Examined missing values.
- Checked empty review records.
- Identified duplicate records within each dataset.
- Checked for exact review overlaps between training and testing data.
- Verified whether overlapping reviews had conflicting labels.

### Data Cleaning Results

| Data Quality Check | Training | Testing |
|---|---:|---:|
| Original records | 25,000 | 25,000 |
| Missing values | 0 | 0 |
| Empty reviews | 0 | 0 |
| Internal duplicates | 96 | 199 |
| Cross-dataset overlapping reviews removed | 123 | 123 |
| Final records | 24,781 | 24,801 |

The overlapping reviews had matching sentiment labels, so no conflicting labels were identified.

The final training and testing datasets contain no exact review overlap.

### Final Sentiment Distribution

| Dataset | Negative | Positive |
|---|---:|---:|
| Training | 12,337 | 12,444 |
| Testing | 12,361 | 12,440 |

Both datasets retain an approximately balanced class distribution.

## 6. Exploratory Data Analysis

Exploratory Data Analysis (EDA) was performed to understand the structure, distribution and characteristics of movie reviews.

### 6.1 Sentiment Distribution

![Sentiment Distribution](visualizations/sentiment_distribution.png)

The sentiment distribution was examined to identify whether one class dominates the dataset.

**Observations:**

- Training data contains 12,337 negative and 12,444 positive reviews.
- Testing data contains 12,361 negative and 12,440 positive reviews.
- Both datasets are nearly balanced.
- No major class imbalance is present.

### 6.2 Review Word Count Distribution

![Review Word Count Distribution](visualizations/review_word_count_distribution.png)

Review lengths were analysed using word counts.

| Statistic | Word Count |
|---|---:|
| Average | 233.99 |
| Median | 174 |
| Minimum | 10 |
| Maximum | 2,470 |

**Observations:**

- The average review contains approximately 234 words.
- The median is lower than the mean.
- The distribution is right-skewed.
- A smaller number of reviews are considerably longer than the majority.

### 6.3 Review Length by Sentiment

![Review Length by Sentiment](visualizations/review_length_by_sentiment.png)

Review lengths were compared between positive and negative categories.

| Sentiment | Average Words | Median Words |
|---|---:|---:|
| Negative | 230.97 | 175 |
| Positive | 236.98 | 174 |

**Observations:**

- Positive reviews have a slightly higher average word count.
- Median word counts are very similar.
- Review length alone is not sufficient to determine sentiment.

### 6.4 Most Frequent Positive Words

![Positive Top Words](visualizations/positive_top_words.png)

Frequently occurring words in positive reviews were examined after stop-word removal.

Some prominent words include:

- film
- movie
- good
- story
- great
- well
- love
- best

**Observation:** Positive reviews contain many words associated with appreciation and favourable opinions.

### 6.5 Most Frequent Negative Words

![Negative Top Words](visualizations/negative_top_words.png)

Frequently occurring words in negative reviews include:

- movie
- film
- like
- even
- bad
- would
- really
- time

**Observation:** Negative reviews frequently contain critical or unfavourable expressions. However, individual words must be interpreted in context.

### 6.6 Positive and Negative Word Cloud Comparison

![Sentiment Wordcloud Comparison](visualizations/sentiment_wordcloud_comparison.png)

Word clouds provide a visual comparison of frequently occurring terms in both sentiment categories.

**Observations:**

- Some common words appear frequently in both classes.
- Words such as `great` have a stronger association with positive reviews.
- Words such as `bad` occur more frequently in negative reviews.
- Frequent word occurrence does not automatically imply sentiment importance.

### 6.7 Logistic Regression Feature Importance

![Logistic Regression Feature Importance](visualizations/logistic_regression_feature_importance.png)

The feature-importance analysis examines the learned Logistic Regression coefficients to identify terms that contribute positively or negatively to the model's sentiment predictions.

- Positive coefficients push predictions towards the positive class.
- Negative coefficients push predictions towards the negative class.
- Coefficients describe learned associations and do not imply that a word always has the same sentiment in every context.

## 7. Text Preprocessing

Raw text contains HTML tags, URLs, inconsistent casing, punctuation and common words that may not contribute much to classification.

A custom preprocessing function was developed to prepare the reviews for feature extraction.

### Preprocessing Operations

| Operation | Purpose |
|---|---|
| Lowercasing | Standardize text |
| HTML removal | Remove HTML tags |
| URL removal | Remove web addresses |
| Contraction expansion | Preserve negation meaning |
| Alphabetic extraction | Retain alphabetic words |
| Stop-word removal | Remove common low-information words |
| Negation preservation | Retain important negative expressions |

### Important: Preserving Negation

A normal stop-word list may remove words such as:

- not
- no
- never
- don't
- didn't
- can't

These words can completely change the meaning of a review.

For example:

`The movie was good.`

`The movie was not good.`

Removing `not` would make both reviews appear similar after preprocessing.

To avoid this, important negation words were preserved during stop-word removal.

### Preprocessing Impact

![Preprocessing Impact](visualizations/preprocessing_impact.png)

| Statistic | Original | Cleaned |
|---|---:|---:|
| Average words | 233.99 | 122.75 |
| Median words | 174 | 91 |

**Average word reduction: 47.60%**

The preprocessing function reduced unnecessary text while retaining important sentiment-related information.

## 8. TF-IDF Feature Extraction

Machine learning algorithms require numerical inputs. Therefore, the cleaned review text was converted into numerical features using **TF-IDF (Term Frequency–Inverse Document Frequency)**.

TF-IDF measures the importance of a word in a document relative to its occurrence across the document collection.

### TF-IDF Formula

**1. Term Frequency (TF)**

Measures how frequently a term appears in a document.

**TF(t, d) = Count of term t in document d / Total number of terms in document d**

**2. Inverse Document Frequency (IDF)**

Measures how important a term is across the entire document collection.

**IDF(t) = log(N / DF(t))**

**3. TF-IDF**

Combines Term Frequency and Inverse Document Frequency to calculate the importance of a term.

**TF-IDF(t, d) = TF(t, d) × IDF(t)**

Where:

- `t` represents a term.
- `d` represents a document.
- `N` represents the total number of documents.
- `DF(t)` represents the number of documents containing term `t`.
- `log` represents the logarithm.

### Vectorizer Configuration

| Parameter | Value |
|---|---|
| Maximum Features | 50,000 |
| N-gram Range | (1, 2) |
| Minimum Document Frequency | 2 |
| Maximum Document Frequency | 0.95 |
| Sublinear TF | True |

Both unigrams and bigrams were included.

- Unigrams represent individual words.
- Bigrams represent consecutive two-word combinations.

### Resulting Feature Matrices

| Dataset | Matrix Shape |
|---|---|
| Training | (24,781, 50,000) |
| Testing | (24,801, 50,000) |

The training matrix was approximately 99.75% sparse.

**Important:** The TF-IDF vectorizer was fitted only on training data. Testing data was transformed using the already-fitted vectorizer to prevent data leakage.

## 9. Model Development

Two supervised machine learning algorithms were implemented and compared.

### 9.1 Logistic Regression

Logistic Regression is a supervised classification algorithm that estimates the probability of a class using a logistic function.

It is commonly used for binary classification problems.

**Configuration:**

| Parameter | Value |
|---|---|
| Maximum Iterations | 1,000 |
| Random State | 42 |

**Training Time:** Approximately 1.25 seconds.

### 9.2 Multinomial Naive Bayes

Multinomial Naive Bayes is a probabilistic classification algorithm based on Bayes' theorem.

It is commonly applied to text classification tasks.

**Configuration:**

| Parameter | Value |
|---|---|
| Alpha | 1.0 |

**Training Time:** Approximately 0.03 seconds.

Both models were trained using the same TF-IDF training features and training labels.

## 10. Model Evaluation

The trained models were evaluated on the held-out testing dataset containing 24,801 reviews.

### Evaluation Metrics

| Metric | Meaning |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of predicted positive cases that are correct |
| Recall | Proportion of actual positive cases correctly identified |
| F1-score | Harmonic mean of precision and recall |

### 10.1 Performance Comparison

![Model Performance Dashboard](visualizations/model_performance_dashboard.png)

| Metric | Logistic Regression | Multinomial Naive Bayes |
|---|---:|---:|
| Accuracy | **89.64%** | 86.87% |
| Precision | **89.47%** | 88.30% |
| Recall | **89.94%** | 85.10% |
| F1-score | **89.70%** | 86.67% |

**Observation:**

Logistic Regression achieved higher accuracy, recall and F1-score than Multinomial Naive Bayes.

Multinomial Naive Bayes achieved a slightly lower precision and lower overall performance, but trained significantly faster.

### 10.2 Confusion Matrix Comparison

![Confusion Matrix Comparison](visualizations/confusion_matrix_comparison.png)

The confusion matrices show the number of correct and incorrect predictions for each sentiment category.

**Logistic Regression:**

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 11,044 | 1,317 |
| Positive | 1,252 | 11,188 |

**Multinomial Naive Bayes:**

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 10,958 | 1,403 |
| Positive | 1,854 | 10,586 |

**Observations:**

- Logistic Regression correctly classified 22,232 reviews.
- Multinomial Naive Bayes correctly classified 21,544 reviews.
- Logistic Regression produced 688 fewer incorrect predictions.
- Both models were evaluated on the same test dataset.

### 10.3 Model Training Time

![Model Training Time Comparison](visualizations/model_training_time_comparison.png)

| Model | Training Time |
|---|---:|
| Logistic Regression | 1.25 seconds |
| Multinomial Naive Bayes | 0.03 seconds |

**Observation:** Multinomial Naive Bayes trained much faster, while Logistic Regression achieved better test performance.

### 10.4 Final Model Selection

**Selected Model: Logistic Regression**

Logistic Regression was selected as the best-performing model because it achieved:

- 89.64% test accuracy.
- 89.47% precision.
- 89.94% recall.
- 89.70% F1-score.

Although it requires more training time than Naive Bayes, its overall classification performance was stronger.

## 11. Interactive Sentiment Prediction

An interactive prediction interface was developed using IPyWidgets.

The interface allows users to enter a movie review and select a trained machine learning model.

### How It Works

1. Enter a movie review in the text area.
2. Select Logistic Regression or Multinomial Naive Bayes.
3. Click the Analyse Sentiment button.
4. View the predicted sentiment.
5. View the predicted-class probability.

### Sample Prediction Results

| Review Type | Logistic Regression | Confidence |
|---|---|---:|
| Positive | Positive | 90.54% |
| Negative | Negative | 99.39% |
| Mixed | Positive | 75.40% |

The mixed-review example demonstrates that a review containing both favourable and unfavourable expressions may still receive a positive prediction.

**Note:** Confidence refers to the predicted-class probability and is not necessarily a calibrated probability.

## 12. RevTix – Web Application

<sub>Review Analytics</sub>

**Live Application:** [https://revtix.onrender.com](https://revtix.onrender.com)

RevTix is a web application developed to make the movie review sentiment classifier accessible through a simple and interactive interface.

It uses the trained machine learning models and TF-IDF vectorizer to analyse user-provided movie reviews.

### 12.1 Application Features

- **Review Analysis:** Enter a movie review and analyse its sentiment.
- **Model Selection:** Choose between Logistic Regression and Multinomial Naive Bayes.
- **Model Comparison:** Compare predictions from both models for the same review.
- **Sentiment Results:** View positive or negative predictions with probability information.
- **Feature Explanations:** Understand which words contributed towards positive or negative sentiment.
- **Sample Reviews:** Try different sample reviews, including positive, negative and tricky expressions.
- **Light and Dark Modes:** Switch between two interface themes.
- **Methodology and Metrics:** View information about the models and their evaluation results.
- **Responsive Interface:** Access the application on desktop and mobile screens.

### 12.2 How the Application Works

1. The user enters a movie review.
2. The Flask backend receives the review.
3. The review is processed using the same preprocessing approach used during model development.
4. The fitted TF-IDF vectorizer converts the processed text into numerical features.
5. The selected machine learning model predicts the sentiment.
6. The application returns the prediction and probability information.
7. The feature explanation identifies influential words contributing to the prediction.

### 12.3 Feature Explanation

The **How the Model Saw Your Text** feature provides insight into the model's prediction.

It displays words that contributed towards positive and negative sentiment, helping users understand how the Logistic Regression model interpreted the review.

These contributions explain the model's learned associations and should not be treated as a complete explanation of human language or context.

### 12.4 Application Screenshots

#### 1. Light Mode Homepage

![RevTix Light Mode Homepage](screenshots/01-light-mode-homepage.webp)

#### 2. Dark Mode Homepage

![RevTix Dark Mode Homepage](screenshots/02-dark-mode-homepage.webp)

#### 3. Review Input

![RevTix Review Input](screenshots/03-review-input.webp)

#### 4. Positive Sentiment Result

![RevTix Positive Sentiment Result](screenshots/04-positive-sentiment-result.webp)

#### 5. Negative Sentiment Result

![RevTix Negative Sentiment Result](screenshots/05-negative-sentiment-result.webp)

#### 6. Feature Explanations

![RevTix Feature Explanations](screenshots/06-feature-explanations.webp)

#### 7. Model Comparison

![RevTix Model Comparison](screenshots/07-model-comparison.webp)

#### 8. Model Feature Comparison

![RevTix Model Feature Comparison](screenshots/08-model-feature-comparison.webp)

#### 9. Methodology and Metrics

![RevTix Methodology and Metrics](screenshots/09-methodology-and-metrics.webp)

#### 10. Rave Review – Positive Agreement

![RevTix Rave Review](screenshots/10-rave-review-positive-agreement.webp)

#### 11. Harsh Critique – Negative Agreement

![RevTix Harsh Critique](screenshots/11-harsh-critique-negative-agreement.webp)

#### 12. Tricky Phrase Analysis

![RevTix Tricky Phrase Analysis](screenshots/12-tricky-phrase-analysis.webp)

### 12.5 Application Technologies

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| Flask | Web application framework |
| Scikit-learn | Machine learning inference |
| Joblib | Loading saved models |
| HTML | Page structure |
| CSS | Styling and responsive layout |
| JavaScript | Frontend interactions |
| Gunicorn | Production application server |
| Render | Deployment platform |

### 12.6 Deployment

The application is deployed using Render.

**Live URL:** [https://revtix.onrender.com](https://revtix.onrender.com)

The application uses the saved machine learning models and vectorizer. It does not require a paid external AI API.

**Deployment note:** The application uses Render's free service. The service may become inactive after a period without requests, so the first request after inactivity can take longer while it starts again.

## 13. Saved Models

The trained models and fitted TF-IDF vectorizer were saved using Joblib.

### Saved Files

| File | Description |
|---|---|
| `logistic_regression_model.pkl` | Trained Logistic Regression model |
| `naive_bayes_model.pkl` | Trained Multinomial Naive Bayes model |
| `tfidf_vectorizer.pkl` | Fitted TF-IDF vectorizer |

### Model Reloading

```python
import joblib

logistic_model = joblib.load(
    "saved_models/logistic_regression_model.pkl"
)

naive_bayes_model = joblib.load(
    "saved_models/naive_bayes_model.pkl"
)

tfidf_vectorizer = joblib.load(
    "saved_models/tfidf_vectorizer.pkl"
)
```

The saved components were reloaded and tested. Their predictions matched the original trained models on all 24,801 testing records for both classifiers.

The same preprocessing function must be applied to new reviews before using the saved vectorizer.

## 14. Project Structure

The repository contains the original machine learning project and the RevTix web application.

```text
Movie_Review_Sentiment_Classifier/
│
├── saved_models/
│   ├── logistic_regression_model.pkl
│   ├── naive_bayes_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── visualizations/
│   ├── confusion_matrix_comparison.png
│   ├── logistic_regression_feature_importance.png
│   ├── model_performance_dashboard.png
│   ├── model_training_time_comparison.png
│   ├── negative_top_words.png
│   ├── positive_top_words.png
│   ├── preprocessing_impact.png
│   ├── review_length_by_sentiment.png
│   ├── review_word_count_distribution.png
│   ├── sentiment_distribution.png
│   └── sentiment_wordcloud_comparison.png
│
├── screenshots/
│   ├── 01-light-mode-homepage.webp
│   ├── 02-dark-mode-homepage.webp
│   ├── 03-review-input.webp
│   ├── 04-positive-sentiment-result.webp
│   ├── 05-negative-sentiment-result.webp
│   ├── 06-feature-explanations.webp
│   ├── 07-model-comparison.webp
│   ├── 08-model-feature-comparison.webp
│   ├── 09-methodology-and-metrics.webp
│   ├── 10-rave-review-positive-agreement.webp
│   ├── 11-harsh-critique-negative-agreement.webp
│   └── 12-tricky-phrase-analysis.webp
│
├── RevTix_UPDATED/
│   └── RevTix/
│       ├── app.py
│       ├── config.py
│       ├── requirements.txt
│       ├── .gitignore
│       ├── README_APP.md
│       │
│       ├── saved_models/
│       │   ├── logistic_regression_model.pkl
│       │   ├── naive_bayes_model.pkl
│       │   └── tfidf_vectorizer.pkl
│       │
│       ├── templates/
│       ├── static/
│       │   ├── css/
│       │   └── js/
│       │
│       ├── utils/
│       └── tests/
│
├── .gitignore
├── Movie_review_sentiment_classifier.ipynb
├── README.md
└── requirements.txt
```

## 15. How to Run the Project

### Option 1: Google Colab

1. Open the project notebook in Google Colab.
2. Download the IMDb dataset from the [official dataset source](https://ai.stanford.edu/~amaas/data/sentiment/).
3. Upload and extract the dataset in your Colab environment.
4. Update the dataset path if necessary.
5. Execute the notebook cells in sequence.

### Option 2: Run the Notebook Locally

**Step 1: Clone the repository**

```bash
git clone https://github.com/Harshiii3110/Movie_review_sentiment_classifier.git
```

**Step 2: Navigate to the project directory**

```bash
cd Movie_review_sentiment_classifier
```

**Step 3: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 4: Download the dataset**

Download the IMDb Large Movie Review Dataset and extract it separately.

**Step 5: Open the notebook**

```bash
jupyter notebook Movie_review_sentiment_classifier.ipynb
```

**Step 6: Execute the notebook**

Run the cells in order to reproduce the data preparation, EDA, preprocessing, feature extraction, model training and evaluation.

### Option 3: Run RevTix Locally

**Step 1: Navigate to the application directory**

```bash
cd RevTix_UPDATED/RevTix
```

**Step 2: Create a virtual environment**

```bash
python -m venv .venv
```

**Step 3: Activate the virtual environment**

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

**Step 4: Install application dependencies**

```bash
pip install -r requirements.txt
```

**Step 5: Start the Flask application**

```bash
python -m flask --app app run
```

**Step 6: Open the application**

Visit:

```text
http://127.0.0.1:5000
```

### Live Application

You can also access the deployed application directly:

[Open RevTix – Review Analytics](https://revtix.onrender.com)

## 16. Key Learnings

This project provided practical experience in:

- Working with large-scale text datasets.
- Performing data quality checks and duplicate removal.
- Understanding text distributions and word frequencies.
- Implementing NLP preprocessing techniques.
- Preserving negation during stop-word removal.
- Applying TF-IDF with unigrams and bigrams.
- Training and comparing supervised classification algorithms.
- Interpreting classification metrics and confusion matrices.
- Developing an interactive prediction interface.
- Saving, reloading and validating trained models.
- Connecting a trained machine learning model to a Flask backend.
- Developing a frontend using HTML, CSS and JavaScript.
- Creating feature-level explanations for model predictions.
- Deploying a machine learning application using Render.

## 17. Limitations and Future Improvements

### Current Limitations

- The project focuses on binary sentiment classification.
- Sarcasm and complex contextual expressions may be difficult to classify.
- Mixed-sentiment reviews can produce uncertain predictions.
- The models use TF-IDF features rather than deep contextual language representations.
- Predicted probabilities have not been calibrated.
- Manual testing showed that the TF-IDF and Logistic Regression pipeline can struggle with some negated expressions, such as "not bad" and "did not enjoy". This is a known limitation of the current model, even though the training and inference preprocessing were verified to match.

### Future Improvements

- Experiment with Support Vector Machines.
- Explore LSTM and transformer-based models.
- Investigate sarcasm and context-aware sentiment classification.
- Apply probability calibration.
- Add batch sentiment prediction for multiple reviews.
- Improve handling of negation and context-dependent expressions.
- Explore additional model explainability techniques.

## 18. Conclusion

The Movie Review Sentiment Classifier demonstrates an end-to-end NLP workflow using data cleaning, exploratory analysis, text preprocessing, TF-IDF feature extraction, model training, evaluation and interactive prediction.

Two supervised machine learning algorithms, Logistic Regression and Multinomial Naive Bayes, were implemented and compared.

Logistic Regression achieved the best overall test performance with **89.64% accuracy and an 89.70% F1-score**, outperforming Multinomial Naive Bayes on the overall classification metrics.

The project was further extended into **RevTix**, a Flask-based web application that allows users to analyse movie reviews, compare model predictions and understand the words influencing sentiment classification.

Overall, this project demonstrates the complete process of developing, evaluating, saving, explaining and deploying a machine learning-based sentiment analysis system.

---

<p align="center">
  <strong>Movie Review Sentiment Classifier</strong>
  <br>
  From raw movie reviews to meaningful sentiment predictions.
  <br><br>
  Built with Python | NLP | Machine Learning
  <br><br>
  <a href="https://revtix.onrender.com">Explore RevTix</a>
</p>
