"""Tests for the demo page served at /ui (no model needed)."""

import re
from pathlib import Path

from api_helpers import api_client

from crediscore.api.schemas import Application

PAGE = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "crediscore"
    / "api"
    / "static"
    / "index.html"
)
# Fields typed in years on the page and sent as raw day counts.
YEAR_FIELDS = {"AGE": "DAYS_BIRTH", "EMPLOYED": "DAYS_EMPLOYED"}


def page_fields() -> set[str]:
    """Names the page sends to /predict, read from its FIELDS table."""
    names = re.findall(r'^\s*\["([A-Z0-9_]+)",', PAGE.read_text("utf-8"), re.M)
    return {YEAR_FIELDS.get(name, name) for name in names}


def test_the_page_sends_exactly_the_predict_fields() -> None:
    # One unknown name and /predict answers 422 (extra="forbid").
    assert page_fields() == set(Application.model_fields)


def test_the_page_is_served_without_a_model() -> None:
    with api_client() as client:
        response = client.get("/ui/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "CrediScore Inclusion" in response.text


def test_the_root_redirects_to_the_page() -> None:
    with api_client() as client:
        response = client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307)
    assert response.headers["location"] == "/ui/"


def test_the_page_calls_the_api_with_relative_urls() -> None:
    # Relative URLs work both on :8000 and behind nginx (:8080).
    text = PAGE.read_text("utf-8")
    assert 'fetch("../predict"' in text
    assert 'fetch("../model-info")' in text
