"""Local dashboard settings and workflow orchestration."""

import os
import tempfile
from pathlib import Path

from dotenv import dotenv_values, set_key

TIMEZONE_MAP = {
    "US/Eastern (ET)": "US/Eastern",
    "US/Central (CT)": "US/Central",
    "US/Mountain (MT)": "US/Mountain",
    "US/Pacific (PT)": "US/Pacific",
    "US/Hawaii (HT)": "US/Hawaii",
    "US/Alaska (AKT)": "US/Alaska",
    "UTC": "UTC",
}

DEFAULT_TIMEZONE = "US/Eastern (ET)"
Default_Timezone = DEFAULT_TIMEZONE
default_timezone = DEFAULT_TIMEZONE
Timezone_Map = TIMEZONE_MAP
timezone_map = TIMEZONE_MAP


def get_timezone_abbreviation(tz_label: str) -> str:
    """Extract short timezone abbreviation from display label (e.g. 'ET' from 'US/Eastern (ET)')."""
    if "(" in tz_label and tz_label.endswith(")"):
        return tz_label.split("(", 1)[1].rstrip(")")
    return tz_label


def format_kickoff(val, tz: str = DEFAULT_TIMEZONE) -> str:
    """Format a single kickoff timestamp or string into the target timezone."""
    import pandas as pd

    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    val_str = str(val).strip()
    if not val_str:
        return ""
    try:
        iana_tz = TIMEZONE_MAP.get(tz, tz)
        ts = pd.to_datetime(val_str, format="mixed", utc=True)
        if pd.isna(ts):
            return val_str
        return ts.tz_convert(iana_tz).strftime("%Y-%m-%d %H:%M %Z")
    except Exception:
        return val_str


def convert_kickoff_series(series, tz: str = DEFAULT_TIMEZONE):
    """Convert a pandas Series of kickoff timestamps/strings into the target timezone."""
    import pandas as pd

    if not isinstance(series, pd.Series):
        series = pd.Series(series)
    if series.empty:
        return series
    try:
        iana_tz = TIMEZONE_MAP.get(tz, tz)
        dt = pd.to_datetime(series, format="mixed", utc=True, errors="coerce")
        converted = dt.dt.tz_convert(iana_tz)
        formatted = converted.dt.strftime("%Y-%m-%d %H:%M %Z")
        return formatted.where(dt.notna(), series.fillna(""))
    except Exception:
        return series


def read_timezone(root):
    """Read saved timezone preference from .env or environment variable."""
    val = dotenv_values(Path(root) / ".env").get("CFB_TIMEZONE") or os.getenv("CFB_TIMEZONE", "")
    val = val.strip()
    for label, iana in TIMEZONE_MAP.items():
        if val == label or val == iana:
            return label
    return DEFAULT_TIMEZONE


def save_timezone(root, timezone_label):
    """Persist default timezone preference to .env."""
    timezone_label = timezone_label.strip()
    if timezone_label not in TIMEZONE_MAP and timezone_label not in TIMEZONE_MAP.values():
        raise ValueError(f"Unknown timezone: {timezone_label}")
    resolved = timezone_label
    for label, iana in TIMEZONE_MAP.items():
        if timezone_label in (label, iana):
            resolved = label
            break
    path = Path(root) / ".env"
    if path.is_symlink():
        raise ValueError("Refusing to replace a symlinked .env.")
    fd, name = tempfile.mkstemp(prefix=".env-save-", dir=root)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w") as handle:
            if path.exists():
                handle.write(path.read_text())
        set_key(str(temporary), "CFB_TIMEZONE", resolved)
        os.chmod(temporary, 0o600)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_key(root):
    return dotenv_values(Path(root) / ".env").get("CFBD_API_KEY") or os.getenv("CFBD_API_KEY", "")


def save_key(root, key):
    key = key.strip()
    if not key or any(c.isspace() for c in key):
        raise ValueError("Enter a nonempty API key without whitespace.")
    path = Path(root) / ".env"
    if path.is_symlink():
        raise ValueError("Refusing to replace a symlinked .env.")
    fd, name = tempfile.mkstemp(prefix=".env-save-", dir=root)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w") as handle:
            if path.exists():
                handle.write(path.read_text())
        set_key(str(temporary), "CFBD_API_KEY", key)
        os.chmod(temporary, 0o600)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def refresh(
    *,
    data_dir,
    season,
    weeks,
    key,
    emit,
    capture,
    discover,
    assemble,
    forecast,
    season_type="regular",
):
    """Injected operations make failure ordering testable without network requests."""
    if not key:
        raise ValueError("Save an API key in Settings first.")
    from cfb_power.ingestion.cfbd_client import CfbdClient

    client = CfbdClient(api_key=key)
    if weeks is None:
        emit(f"Capturing {season} {season_type}")
        capture(season=season, season_type=season_type, week=None, data_dir=data_dir, client=client)
    else:
        for week in sorted(set(weeks)):
            emit(f"Capturing {season} {season_type} season, week {week}")
            capture(
                season=season,
                season_type=season_type,
                week=week,
                data_dir=data_dir,
                client=client,
            )
    emit("Verifying and assembling snapshots")
    dataset = assemble(discover(data_dir), data_dir)
    emit("Generating forecasts")
    return forecast(dataset, data_dir)
