"""Fast inference for the project's two saved scikit-learn models."""
import joblib
import numpy as np

from config import MODEL_FILES, MODEL_LABELS, VECTORIZER_FILE, MAX_REVIEW_CHARS
from utils.preprocessing import preprocess_text


class PredictionError(ValueError):
    """An input or selection error that can be fixed by the user."""


class SentimentPredictor:
    def __init__(self):
        paths = [*MODEL_FILES.values(), VECTORIZER_FILE]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError("Required model file(s) missing: " + ", ".join(missing))

        # Load once when the Flask process starts. Never reload models per request.
        self.vectorizer = joblib.load(VECTORIZER_FILE)
        self.models = {key: joblib.load(path) for key, path in MODEL_FILES.items()}
        expected = len(self.vectorizer.get_feature_names_out())
        for key, model in self.models.items():
            if getattr(model, "n_features_in_", expected) != expected:
                raise RuntimeError(f"{key} does not match the saved TF-IDF vectorizer.")
            if not hasattr(model, "predict_proba"):
                raise RuntimeError(f"{key} must support probability predictions.")

        self.models_loaded = True
        self.metrics = {
            "logistic_regression": {"label": "Logistic Regression", "accuracy": 89.64,
                "precision": 89.47, "recall": 89.94, "f1": 89.70},
            "naive_bayes": {"label": "Multinomial Naive Bayes", "accuracy": 86.87,
                "precision": 88.30, "recall": 85.10, "f1": 86.67},
        }

    @staticmethod
    def _validate(review):
        if not isinstance(review, str):
            raise PredictionError("Please enter a movie review.")
        review = review.strip()
        if not review:
            raise PredictionError("Please enter a movie review before analysing.")
        if len(review) > MAX_REVIEW_CHARS:
            raise PredictionError(f"Please keep the review under {MAX_REVIEW_CHARS:,} characters.")
        cleaned = preprocess_text(review)
        if not cleaned:
            raise PredictionError("This review has no usable words after cleaning. Please enter a fuller review.")
        return review, cleaned

    def _feature_insights(self, model_key, features, limit=12):
        """Return strongest signed TF-IDF feature contributions for this prediction.

        These are model-feature contributions, not a second language-model explanation.
        Logistic Regression uses feature * coefficient; Naive Bayes uses the
        feature-weighted log-likelihood ratio between positive and negative classes.
        """
        model = self.models[model_key]
        row = features.tocsr()
        indices = row.indices
        values = row.data
        if not len(indices):
            return []
        if model_key == "logistic_regression":
            weights = np.asarray(model.coef_).reshape(-1)
            contributions = values * weights[indices]
        else:
            classes = list(model.classes_)
            if 0 not in classes or 1 not in classes:
                return []
            negative_index, positive_index = classes.index(0), classes.index(1)
            log_probs = np.asarray(model.feature_log_prob_)
            contributions = values * (log_probs[positive_index, indices] - log_probs[negative_index, indices])
        names = self.vectorizer.get_feature_names_out()
        ranked = sorted(zip(indices, contributions), key=lambda item: abs(float(item[1])), reverse=True)
        insights, seen = [], set()
        for feature_index, contribution in ranked:
            phrase = str(names[int(feature_index)]).strip()
            if not phrase or phrase in seen or abs(float(contribution)) < 1e-12:
                continue
            seen.add(phrase)
            insights.append({
                "phrase": phrase,
                "sentiment": "Positive" if contribution > 0 else "Negative",
                "strength": round(abs(float(contribution)), 6),
            })
            if len(insights) >= limit:
                break
        return insights

    def _predict_from_features(self, model_key, features, cleaned, review):
        if model_key not in self.models:
            raise PredictionError("Please select a valid model.")
        model = self.models[model_key]
        predicted = int(model.predict(features)[0])
        raw_probabilities = model.predict_proba(features)[0]
        probability_by_class = {int(label): float(prob)
                                for label, prob in zip(model.classes_, raw_probabilities)}
        sentiment = "Positive" if predicted == 1 else "Negative"
        confidence = probability_by_class[predicted] * 100.0
        return {
            "model": MODEL_LABELS[model_key], "model_key": model_key,
            "sentiment": sentiment, "confidence": round(confidence, 2),
            "cleaned_review": cleaned, "insights": self._feature_insights(model_key, features), "review_length": len(review),
            "word_count": len(review.split()),
            "probabilities": {
                "negative": round(probability_by_class.get(0, 0.0) * 100.0, 2),
                "positive": round(probability_by_class.get(1, 0.0) * 100.0, 2),
            },
            "confidence_note": "This is the model's predicted-class probability, not a guarantee of correctness.",
        }

    def predict(self, review, model_key="logistic_regression"):
        original, cleaned = self._validate(review)
        # One preprocessing pass and one vectorizer transform for the selected model.
        features = self.vectorizer.transform([cleaned])
        return self._predict_from_features(model_key, features, cleaned, original)

    def compare(self, review):
        original, cleaned = self._validate(review)
        # Shared preprocessing + TF-IDF transform; only the two classifiers run below.
        features = self.vectorizer.transform([cleaned])
        return {
            "review_length": len(original), "word_count": len(original.split()),
            "cleaned_review": cleaned,
            "results": [self._predict_from_features(key, features, cleaned, original)
                        for key in ("logistic_regression", "naive_bayes")],
        }
