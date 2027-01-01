from fastapi.testclient import TestClient
from src.api.main import app

def test_health() : 
    with TestClient(app) as client : 
        response = client.get("/health")
        assert response.status_code==200
        assert response.json()["status"] == "ok"
        assert response.json()["model loaded"] is True

def test_valid_predict() : 
    input_data = {f"V{i}" : 0.0 for i in range(1,29)}
    input_data["Amount"] = 100.0
    input_data["Time"] = 0.0

    with TestClient(app) as client : 
        response = client.post("/predict", json=input_data)
        assert response.status_code == 200
        data = response.json()
        assert "is_fraud" in data
        assert "fraud_probability" in data
        assert data["model_version"] == "champion"

def test_invalide_predict() : 
    input_data = {f"V{i}" : 0.0 for i in range(1,29)}
    input_data["Amount"] = -100.0
    input_data["Time"] = 0.0

    with TestClient(app) as client : 
        response = client.post("/predict", json=input_data)
        assert response.status_code == 422