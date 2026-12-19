"""The Streamlit login screen refuses to send a password over plain http to another machine."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[2] / "frontend" / "app.py")


@pytest.mark.parametrize("api_base,form_shown", [
    ("http://127.0.0.1:8000/api/v1", True),
    ("http://api:8000/api/v1", True),          # the API inside the Docker network
    ("https://qa.example.com/api/v1", True),
    ("http://203.0.113.5:8000/api/v1", False),
    ("http://qa.example.com/api/v1", False),
])
def test_login_form_only_over_safe_connections(monkeypatch, api_base, form_shown):
    monkeypatch.setenv("API_BASE", api_base)
    monkeypatch.delenv("ALLOW_INSECURE_HTTP", raising=False)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert bool(at.text_input) == form_shown
    assert bool(at.error) != form_shown


def test_insecure_http_can_be_allowed_on_purpose(monkeypatch):
    monkeypatch.setenv("API_BASE", "http://203.0.113.5:8000/api/v1")
    monkeypatch.setenv("ALLOW_INSECURE_HTTP", "true")
    assert AppTest.from_file(APP, default_timeout=30).run().text_input
