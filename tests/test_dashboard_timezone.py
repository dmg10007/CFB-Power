"""Tests for timezone selection and kickoff rendering in the dashboard."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_timezone_selection():
    app_path = Path(__file__).resolve().parents[1] / "src" / "cfb_power" / "dashboard.py"
    at = AppTest.from_file(str(app_path)).run(timeout=10)
    assert len(at.exception) == 0

    sb = at.sidebar.selectbox(key="sidebar_tz")
    ft = at.selectbox(key="forecast_tz")
    assert sb.value == "US/Eastern (ET)"
    assert ft.value == "US/Eastern (ET)"

    # Verify initial converted kickoff in forecast table
    found_initial = False
    for df in at.dataframe:
        if "kickoff_utc" in df.value.columns and not df.value.empty:
            assert (
                "EDT" in df.value["kickoff_utc"].iloc[0] or "EST" in df.value["kickoff_utc"].iloc[0]
            )
            found_initial = True
            break
    assert found_initial

    # Change to Central time via forecast selectbox
    ft.select("US/Central (CT)").run(timeout=10)
    assert len(at.exception) == 0
    assert at.sidebar.selectbox(key="sidebar_tz").value == "US/Central (CT)"
    assert at.selectbox(key="forecast_tz").value == "US/Central (CT)"
    for df in at.dataframe:
        if "kickoff_utc" in df.value.columns and not df.value.empty:
            assert (
                "CDT" in df.value["kickoff_utc"].iloc[0] or "CST" in df.value["kickoff_utc"].iloc[0]
            )
            break

    # Change to Pacific time via sidebar selectbox
    at.sidebar.selectbox(key="sidebar_tz").select("US/Pacific (PT)").run(timeout=10)
    assert len(at.exception) == 0
    assert at.sidebar.selectbox(key="sidebar_tz").value == "US/Pacific (PT)"
    assert at.selectbox(key="forecast_tz").value == "US/Pacific (PT)"
    for df in at.dataframe:
        if "kickoff_utc" in df.value.columns and not df.value.empty:
            assert (
                "PDT" in df.value["kickoff_utc"].iloc[0] or "PST" in df.value["kickoff_utc"].iloc[0]
            )
            break

    # Change to UTC
    at.selectbox(key="forecast_tz").select("UTC").run(timeout=10)
    assert len(at.exception) == 0
    assert at.sidebar.selectbox(key="sidebar_tz").value == "UTC"
    assert at.selectbox(key="forecast_tz").value == "UTC"
    for df in at.dataframe:
        if "kickoff_utc" in df.value.columns and not df.value.empty:
            assert "UTC" in df.value["kickoff_utc"].iloc[0]
            break

    # Switch to Cards view and verify kickoff timestamp in card
    at.sidebar.selectbox(key="sidebar_tz").select("US/Central (CT)").run(timeout=10)
    for r in at.radio:
        if "Cards" in r.options:
            r.set_value("Cards").run(timeout=10)
            break
    card_texts = [m.value for m in at.markdown if "📅" in m.value]
    assert len(card_texts) > 0
    assert any("CDT" in t or "CST" in t for t in card_texts)
