"""Smoke test ensuring the ChurnIQ Streamlit app renders all pages and prediction flow cleanly."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"


def test_streamlit_app_renders_all_pages_and_predicts():
    at = AppTest.from_file(str(APP_PATH), default_timeout=25).run()
    assert not at.exception, f"Executive Overview raised: {at.exception}"

    for page in [
        "Customer Analytics",
        "Model Performance",
        "Business Insights",
    ]:
        at.sidebar.radio[0].set_value(page).run(timeout=25)
        assert not at.exception, f"Page '{page}' raised: {at.exception}"

    # Verify Churn Prediction page renders AND executes form submission end-to-end
    at.sidebar.radio[0].set_value("Churn Prediction").run(timeout=25)
    assert not at.exception, f"Churn Prediction initial render raised: {at.exception}"
    assert len(at.button) >= 1
    at.button[0].click().run(timeout=25)
    assert not at.exception, f"Churn Prediction submit raised: {at.exception}"
    assert len(at.error) == 0, f"Churn Prediction emitted error: {[e.value for e in at.error]}"
