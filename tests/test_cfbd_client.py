"""Offline regression tests for the CFBD request contract."""

import json
from unittest.mock import MagicMock, patch

from cfb_power.ingestion.cfbd_client import CfbdClient

GAME_ID = 401856766


def test_advanced_box_uses_id_parameter_and_returns_response():
    client = CfbdClient(api_key="test-key")
    response = {"teams": {}}
    with patch.object(client, "get_json", return_value=response) as get_json:
        assert client.get_advanced_box(GAME_ID) is response
    get_json.assert_called_once_with("/game/box/advanced", {"id": GAME_ID})


def test_advanced_box_request_url_headers_and_timeout():
    response_payload = {"teams": {}}
    response = MagicMock()
    response.__enter__.return_value = response
    response.read.return_value = json.dumps(response_payload).encode("utf-8")
    client = CfbdClient(api_key="test-key", timeout=7.0)
    with patch(
        "cfb_power.ingestion.cfbd_client.urllib.request.urlopen", return_value=response
    ) as urlopen:
        assert client.get_advanced_box(GAME_ID) == response_payload
    urlopen.assert_called_once()
    request = urlopen.call_args.args[0]
    assert request.full_url == f"https://api.collegefootballdata.com/game/box/advanced?id={GAME_ID}"
    assert request.get_header("Authorization") == "Bearer test-key"
    assert request.get_header("Accept") == "application/json"
    assert urlopen.call_args.kwargs == {"timeout": 7.0}


def test_get_lines_calls_lines_endpoint():
    client = CfbdClient(api_key="test-key")
    response = [{"id": 1, "lines": []}]
    with patch.object(client, "get_json", return_value=response) as get_json:
        result = client.get_lines(season=2026, week=8)
    assert result is response
    get_json.assert_called_once_with("/lines", {"year": 2026, "seasonType": "regular", "week": 8})


def test_upgraded_endpoints_client_methods():
    client = CfbdClient(api_key="test-key")

    with patch.object(client, "get_json", return_value=[{"gameId": 123}]) as mock_get:
        res = client.get_game_advanced_stats(season=2026, week=8)
        assert res == [{"gameId": 123}]
        mock_get.assert_called_once_with(
            "/stats/game/advanced", {"year": 2026, "seasonType": "regular", "week": 8}
        )

    with patch.object(
        client, "get_json", return_value=[{"team": "Georgia", "talent": 950.0}]
    ) as mock_get:
        res = client.get_talent(season=2026)
        assert res == [{"team": "Georgia", "talent": 950.0}]
        mock_get.assert_called_once_with("/talent", {"year": 2026})

    with patch.object(
        client, "get_json", return_value=[{"team": "Georgia", "percentPPA": 0.65}]
    ) as mock_get:
        res = client.get_returning_production(season=2026)
        assert res == [{"team": "Georgia", "percentPPA": 0.65}]
        mock_get.assert_called_once_with("/player/returning", {"year": 2026})

    with patch.object(client, "get_json", return_value=[{"id": 1, "windSpeed": 12.0}]) as mock_get:
        res = client.get_weather(season=2026, week=8)
        assert res == [{"id": 1, "windSpeed": 12.0}]
        mock_get.assert_called_once_with(
            "/games/weather", {"year": 2026, "seasonType": "regular", "week": 8}
        )

    with patch.object(client, "get_json", return_value=[{"id": "d1"}]) as mock_get:
        res = client.get_drives(season=2026, week=8)
        assert res == [{"id": "d1"}]
        mock_get.assert_called_once_with(
            "/drives", {"year": 2026, "seasonType": "regular", "week": 8}
        )

    with patch.object(
        client, "get_json", return_value=[{"team": "Georgia", "rating": 28.5}]
    ) as mock_get:
        res = client.get_sp_ratings(season=2026)
        assert res == [{"team": "Georgia", "rating": 28.5}]
        mock_get.assert_called_once_with("/ratings/sp", {"year": 2026})

    with patch.object(
        client, "get_json", return_value=[{"season": 2026, "team": "Georgia"}]
    ) as mock_get:
        res = client.get_season_advanced_stats(season=2026)
        assert res == [{"season": 2026, "team": "Georgia"}]
        mock_get.assert_called_once_with("/stats/season/advanced", {"year": 2026})
