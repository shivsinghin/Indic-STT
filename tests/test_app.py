import json
from pathlib import Path

from fastapi.testclient import TestClient

from app import LANGUAGE_NAME_TO_CODE, app

ROOT = Path(__file__).resolve().parent.parent


def test_language_codes_match_model_vocab():
    vocab = json.loads((ROOT / "model" / "assest" / "vocab.json").read_text(encoding="utf-8"))
    assert set(LANGUAGE_NAME_TO_CODE.values()) == set(vocab)


def test_index_page_loads():
    # No "with" block, so the startup hook (model loading) is skipped.
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert "Bodo" in response.text
