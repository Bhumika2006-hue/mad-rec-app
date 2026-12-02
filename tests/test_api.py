from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from therapy.engine import DEFAULT_DB

pytestmark = pytest.mark.skipif(not Path(DEFAULT_DB).exists(), reason="KG snapshot not built")


@pytest.fixture(scope="module")
def client():
    import sys
    sys.path.insert(0, "backend")
    from app.main import app
    return TestClient(app)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_therapy_confirmed_vs_model(client):
    ok = client.post("/api/therapy", json={"organ": "LUAD", "findings": [{"gene": "EGFR", "alteration": "L858R", "assay": "NGS_DNA"}]}).json()
    assert ok["options"] and ok["audit"]["input_sha256"] and "Research use only" in ok["disclaimer"]
    inferred = client.post("/api/therapy", json={"organ": "LUAD", "findings": [{"gene": "EGFR", "alteration": "L858R", "assay": "MODEL", "source": "model"}]}).json()
    assert inferred["options"] == [] and inferred["reflex_plan"]


def test_validation_rejects_bad_input(client):
    assert client.post("/api/therapy", json={"organ": "BREAST", "findings": []}).status_code == 422
    assert client.post("/api/therapy", json={"organ": "LUAD", "findings": [{"gene": "EGFR; DROP", "alteration": "x"}]}).status_code == 422


def test_slide_endpoint_reports_not_ready_instead_of_crashing(client):
    r = client.post("/api/slide", data={"organ": "LUAD"}, files={"file": ("a.png", b"not an image", "image/png")})
    assert r.status_code in (503, 200)  # 503 while models are unavailable (as in CI); never a 500


def test_slide_rejects_bad_extension_and_organ(client):
    assert client.post("/api/slide", data={"organ": "BREAST"}, files={"file": ("a.png", b"x", "image/png")}).status_code == 422
    assert client.get("/api/jobs/doesnotexist").status_code == 404
