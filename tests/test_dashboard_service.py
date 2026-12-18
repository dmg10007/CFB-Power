from unittest.mock import Mock

import pandas as pd
import pytest

from cfb_power.dashboard_service import (
    DEFAULT_TIMEZONE,
    convert_kickoff_series,
    format_kickoff,
    get_timezone_abbreviation,
    read_key,
    read_timezone,
    refresh,
    save_key,
    save_timezone,
)


def test_save_preserves_settings_and_is_private(tmp_path):
    path = tmp_path / ".env"
    path.write_text("CFB_DATA_DIR=data\nOTHER=value\n")
    save_key(tmp_path, "test-secret")
    assert read_key(tmp_path) == "test-secret"
    assert "OTHER=value" in path.read_text()
    assert path.stat().st_mode & 0o777 == 0o600
    assert not list(tmp_path.glob(".env-save-*"))


def test_reject_bad_key(tmp_path):
    with pytest.raises(ValueError):
        save_key(tmp_path, "bad key")
    assert not (tmp_path / ".env").exists()


def test_reject_symlink(tmp_path):
    target = tmp_path / "target"
    target.write_text("unchanged")
    (tmp_path / ".env").symlink_to(target)
    with pytest.raises(ValueError):
        save_key(tmp_path, "secret")
    assert target.read_text() == "unchanged"


def test_capture_failure_stops_pipeline(tmp_path):
    capture, discover, assemble, forecast = (
        Mock(side_effect=RuntimeError("failed")),
        Mock(),
        Mock(),
        Mock(),
    )
    with pytest.raises(RuntimeError):
        refresh(
            data_dir=tmp_path,
            season=2026,
            weeks=[6, 7],
            key="fake",
            emit=Mock(),
            capture=capture,
            discover=discover,
            assemble=assemble,
            forecast=forecast,
        )
    discover.assert_not_called()
    assemble.assert_not_called()
    forecast.assert_not_called()


def test_pipeline_uses_returned_dataset(tmp_path):
    capture, discover, assemble, forecast = (
        Mock(),
        Mock(return_value=["snapshot"]),
        Mock(return_value="exact-dataset"),
        Mock(return_value="run"),
    )
    assert (
        refresh(
            data_dir=tmp_path,
            season=2026,
            weeks=[7, 6, 6],
            key="fake",
            emit=Mock(),
            capture=capture,
            discover=discover,
            assemble=assemble,
            forecast=forecast,
        )
        == "run"
    )
    assert [call.kwargs["week"] for call in capture.call_args_list] == [6, 7]
    forecast.assert_called_once_with("exact-dataset", tmp_path)


def test_timezone_abbreviation():
    assert get_timezone_abbreviation("US/Eastern (ET)") == "ET"
    assert get_timezone_abbreviation("US/Central (CT)") == "CT"
    assert get_timezone_abbreviation("US/Mountain (MT)") == "MT"
    assert get_timezone_abbreviation("US/Pacific (PT)") == "PT"
    assert get_timezone_abbreviation("UTC") == "UTC"


def test_format_kickoff():
    val = "2026-10-27 23:00 UTC"
    assert format_kickoff(val, "US/Eastern (ET)") == "2026-10-27 19:00 EDT"
    assert format_kickoff(val, "US/Central (CT)") == "2026-10-27 18:00 CDT"
    assert format_kickoff(val, "US/Mountain (MT)") == "2026-10-27 17:00 MDT"
    assert format_kickoff(val, "US/Pacific (PT)") == "2026-10-27 16:00 PDT"
    assert format_kickoff(val, "UTC") == "2026-10-27 23:00 UTC"

    # Winter (standard time) test
    winter_val = "2026-11-28 17:00 UTC"
    assert format_kickoff(winter_val, "US/Eastern (ET)") == "2026-11-28 12:00 EST"
    assert format_kickoff(winter_val, "US/Central (CT)") == "2026-11-28 11:00 CST"

    # Edge cases
    assert format_kickoff(None) == ""
    assert format_kickoff("") == ""
    assert format_kickoff("   ") == ""
    assert format_kickoff("not-a-date") == "not-a-date"


def test_convert_kickoff_series():
    s = pd.Series(
        [
            "2026-10-27 23:00 UTC",
            "2026-11-28 17:00 UTC",
            "",
            None,
            "unparseable",
        ]
    )
    converted = convert_kickoff_series(s, "US/Eastern (ET)")
    assert converted.iloc[0] == "2026-10-27 19:00 EDT"
    assert converted.iloc[1] == "2026-11-28 12:00 EST"
    assert converted.iloc[2] == ""
    assert converted.iloc[3] == ""
    assert converted.iloc[4] == "unparseable"

    # Empty series
    empty = pd.Series([], dtype=object)
    assert convert_kickoff_series(empty).empty


def test_save_and_read_timezone(tmp_path):
    # Default when .env missing or empty
    assert read_timezone(tmp_path) == DEFAULT_TIMEZONE

    # Save preference
    save_timezone(tmp_path, "US/Pacific (PT)")
    assert read_timezone(tmp_path) == "US/Pacific (PT)"
    env_content = (tmp_path / ".env").read_text()
    assert (
        "CFB_TIMEZONE='US/Pacific (PT)'" in env_content
        or 'CFB_TIMEZONE="US/Pacific (PT)"' in env_content
        or "CFB_TIMEZONE=US/Pacific (PT)" in env_content
    )

    # Save by IANA name resolves to canonical key
    save_timezone(tmp_path, "US/Central")
    assert read_timezone(tmp_path) == "US/Central (CT)"

    # Reject invalid timezone
    with pytest.raises(ValueError, match="Unknown timezone"):
        save_timezone(tmp_path, "Invalid/Timezone")

    # Reject symlink
    target = tmp_path / "target"
    target.write_text("unchanged")
    (tmp_path / ".env").unlink()
    (tmp_path / ".env").symlink_to(target)
    with pytest.raises(ValueError, match="Refusing to replace a symlinked .env"):
        save_timezone(tmp_path, "US/Eastern (ET)")
