import app as app_module


def test_health_route():
    client = app_module.app.test_client()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json()["models_loaded"] is True


def test_predict_validation():
    client = app_module.app.test_client()
    response = client.post("/api/predict", json={"review": "   ", "model": "logistic_regression"})
    assert response.status_code == 400
    assert response.get_json()["ok"] is False
