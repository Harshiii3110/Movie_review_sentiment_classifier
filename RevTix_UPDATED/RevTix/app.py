from flask import Flask, jsonify, render_template, request
from utils.prediction import SentimentPredictor, PredictionError

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=64 * 1024, JSON_SORT_KEYS=False)
predictor = SentimentPredictor()


@app.get("/")
def home():
    return render_template("index.html", metrics=predictor.metrics)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "models_loaded": predictor.models_loaded,
                    "available_models": list(predictor.models.keys())})


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    try:
        result = predictor.predict(payload.get("review", ""), payload.get("model", "logistic_regression"))
        return jsonify({"ok": True, **result})
    except PredictionError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"ok": False, "error": "Prediction failed. Check the local server terminal for details."}), 500


@app.post("/api/compare")
def compare():
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify({"ok": True, **predictor.compare(payload.get("review", ""))})
    except PredictionError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception:
        app.logger.exception("Model comparison failed")
        return jsonify({"ok": False, "error": "Model comparison failed. Check the local server terminal for details."}), 500


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"ok": False, "error": "The request is too large. Please use a shorter review."}), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
