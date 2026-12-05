import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.service import app, urgent_override

def test_health_endpoint():
    client = app.test_client()
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json

def test_urgent_rule_precedes_model():
    assert urgent_override("Perdí la visión de repente") is True

def test_chat_requires_message():
    client = app.test_client()
    response = client.post("/chat", json={})
    assert response.status_code == 400

def test_agent_routes_urgent_case():
    client = app.test_client()
    response = client.post("/agent", json={"message": "Perdí la visión de repente"})
    assert response.status_code == 200
    assert response.json["action"] == "derivar_atencion_urgente"
