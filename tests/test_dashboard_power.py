from pathlib import Path

from cfb_power.dashboard_power import get_live_power_rankings, load_enrichment_data


def test_get_live_power_rankings_with_active_data():
    rankings_obj, df, names = get_live_power_rankings(Path("data"))
    assert rankings_obj is not None
    assert df is not None
    assert len(df) > 50
    assert "team_name" in df.columns
    assert "power_rating" in df.columns
    assert "tier" in df.columns
    assert df["team_name"].iloc[0] != ""

    # Verify that enriched metrics are populated with non-zero values
    assert df["talent_score"].max() > 0.0
    assert df["success_rate"].max() > 0.0
    assert df["ppa_per_play"].abs().max() > 0.0
    assert df["havoc_rate"].max() > 0.0
    assert df["stuff_rate"].max() > 0.0
    assert df["line_yards"].max() > 0.0
    assert df["power_success"].max() > 0.0


def test_load_enrichment_data(tmp_path):
    # Empty dir with allow_fetch=False returns empty dicts immediately without network calls
    talent, ret, adv = load_enrichment_data(tmp_path, season=2026, allow_fetch=False)
    assert isinstance(talent, dict)
    assert isinstance(ret, dict)
    assert isinstance(adv, dict)
    assert len(talent) == 0

    # Populated mock files are read correctly offline
    processed = tmp_path / "processed"
    processed.mkdir(parents=True)
    (processed / "team_talent.json").write_text('{"Georgia": 1000.0}', encoding="utf-8")
    (processed / "returning_production.json").write_text('{"Georgia": 0.75}', encoding="utf-8")
    (processed / "advanced_metrics.json").write_text(
        '{"Georgia": {"ppa_per_play": 0.35}}', encoding="utf-8"
    )

    talent, ret, adv = load_enrichment_data(tmp_path, season=2026, allow_fetch=False)
    assert talent == {"Georgia": 1000.0}
    assert ret == {"Georgia": 0.75}
    assert adv == {"Georgia": {"ppa_per_play": 0.35}}
