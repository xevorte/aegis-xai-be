"""Smoke test API: 1 payload valid -> 200, 1 payload invalid (BMI) -> 422."""
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

VALID_PAYLOAD = {
    "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 28.5, "Smoker": 0,
    "Stroke": 0, "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 1,
    "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0,
    "GenHlth": 3, "MentHlth": 2, "PhysHlth": 1, "DiffWalk": 0, "Sex": 1,
    "Age": 9, "Education": 4, "Income": 6,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_lite_validation_ok_shape():
    # Tanpa model termuat akan 500 (ekspektasi di CI tanpa artefak),
    # tapi validasi Pydantic harus lolos dulu (bukan 422).
    r = client.post("/api/predict-lite", json=VALID_PAYLOAD)
    assert r.status_code in (200, 500)


def test_predict_invalid_bmi_rejected():
    bad = dict(VALID_PAYLOAD, BMI=-5)
    r = client.post("/api/predict", json=bad)
    assert r.status_code == 422


def test_predict_invalid_age_rejected():
    bad = dict(VALID_PAYLOAD, Age=99)
    r = client.post("/api/predict", json=bad)
    assert r.status_code == 422


def test_predict_all_shape():
    # Tanpa artefak model akan 500; bila model ada, kontrak harus lengkap.
    r = client.post("/api/predict-all", json=VALID_PAYLOAD)
    assert r.status_code in (200, 500)
    if r.status_code == 200:
        data = r.json()
        assert data["status"] == "success"
        assert set(data["conditions"]) == {
            "diabetes", "hypertension", "high_cholesterol",
            "heart_disease", "stroke",
        }
        assert data["conditions"]["diabetes"]["evidence_level"] == "internal_evaluation"
        assert "base_value" in data["conditions"]["diabetes"]["explainable_ai"]
        assert data["conditions"]["stroke"]["evidence_level"] == "preliminary"
        assert data["conditions"]["stroke"]["validated"] is False


def test_predict_unknown_condition_404():
    r = client.post("/api/predict/unknown_disease", json=VALID_PAYLOAD)
    assert r.status_code == 404


def test_list_models_includes_baseline():
    r = client.get("/v1/models")
    assert r.status_code == 200
    keys = [m["key"] for m in r.json()["core_models"]]
    assert keys == ["logreg", "rf", "xgb", "cnn1d"]


def test_predict_and_best_shape():
    r = client.post("/api/predict", json=VALID_PAYLOAD)
    assert r.status_code in (200, 500)
    if r.status_code == 200:
        data = r.json()
        assert "base_value" in data["explainable_ai"]
        assert all("decision_threshold" in m for m in data["model_predictions"])

    rb = client.post("/api/predict-best", json=VALID_PAYLOAD)
    assert rb.status_code in (200, 500)
    if rb.status_code == 200:
        assert "base_value" in rb.json()["explainable_ai"]
