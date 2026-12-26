from fastapi.testclient import TestClient
from app.main import app
client = TestClient(app)

def test_health_reports_unconfigured_or_ready():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["vector_store"] in {"ready", "not_configured"}
