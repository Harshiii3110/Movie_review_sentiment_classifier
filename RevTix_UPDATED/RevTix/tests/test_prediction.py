from utils.prediction import SentimentPredictor


def test_both_models_return_valid_probabilities():
    predictor = SentimentPredictor()
    for model in ("logistic_regression", "naive_bayes"):
        result = predictor.predict("The acting was excellent and the story was moving.", model)
        assert result["sentiment"] in {"Positive", "Negative"}
        assert 0 <= result["confidence"] <= 100
        assert abs(result["probabilities"]["negative"] + result["probabilities"]["positive"] - 100) < 0.1


def test_compare_runs_both_models():
    result = SentimentPredictor().compare("A very entertaining movie with a great cast.")
    assert [r["model_key"] for r in result["results"]] == ["logistic_regression", "naive_bayes"]


def test_predictions_include_signed_model_feature_insights():
    predictor = SentimentPredictor()
    result = predictor.predict(
        "A brilliant and wonderful movie with excellent acting.",
        "logistic_regression",
    )
    assert result["insights"]
    assert all(item["sentiment"] in {"Positive", "Negative"} for item in result["insights"])
    assert all(isinstance(item["phrase"], str) and item["phrase"] for item in result["insights"])
