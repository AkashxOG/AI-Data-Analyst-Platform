import io
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from bi_copilot.insights import generate_insights, kpis
from bi_copilot.reports import build_excel, build_pdf, build_summary_csv

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_reports(sales_df, profile, roles):
    ins = generate_insights(sales_df, roles)
    k = kpis(sales_df, roles)
    pdf = build_pdf(sales_df, profile, roles, ins, k, "sales.csv",
                    [{"role": "user", "content": "Total revenue — please?"}, {"role": "assistant", "content": "**42** ↔ ok"}])
    assert pdf[:4] == b"%PDF" and len(pdf) > 20_000
    xlsx = build_excel({"KPIs": pd.DataFrame([k]), "Data": sales_df.head(50)})
    sheets = pd.read_excel(io.BytesIO(xlsx), sheet_name=None)
    assert set(sheets) == {"KPIs", "Data"} and len(sheets["Data"]) == 50
    csv = pd.read_csv(io.BytesIO(build_summary_csv(k, ins, profile)))
    assert {"KPI", "Insight", "Quality"} <= set(csv["section"])


def test_app_runs_end_to_end_in_demo_mode(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    assert len(at.tabs) == 6
    at.chat_input(key="chat_input").set_value("Which product has the highest sales?").run()
    assert not at.exception
    assert "highest total revenue" in at.chat_message[-1].markdown[0].value
    at.button(key="gen_reports").click().run()
    assert not at.exception
    assert any("Reports ready" in s.value for s in at.success)
