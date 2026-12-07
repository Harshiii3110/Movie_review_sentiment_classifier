from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_models"
MAX_REVIEW_CHARS = 10_000
MODEL_FILES = {
    "logistic_regression": MODEL_DIR / "logistic_regression_model.pkl",
    "naive_bayes": MODEL_DIR / "naive_bayes_model.pkl",
}
VECTORIZER_FILE = MODEL_DIR / "tfidf_vectorizer.pkl"
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "naive_bayes": "Multinomial Naive Bayes",
}
