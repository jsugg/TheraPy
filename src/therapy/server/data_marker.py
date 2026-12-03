"""Refuse to start on a data directory that is not the encrypted volume.

With `THERAPY_REQUIRE_DATA_MARKER=1`, the data directory must hold a regular
`.encrypted-volume` file, created once on the mounted volume. A volume that
failed to mount leaves an empty directory in its place; without this check
the app would write to the unencrypted disk. The same setting keeps file
exports inside the data directory.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

MARKER_NAME = ".encrypted-volume"
_SETTING = "THERAPY_REQUIRE_DATA_MARKER"


class DataVolumeRefused(RuntimeError):
    pass


def _required() -> bool:
    setting = os.environ.get(_SETTING, "")
    if setting in ("", "0"):
        return False
    if setting != "1":
        raise DataVolumeRefused(
            f"{_SETTING} must be 1, 0 or unset, not {setting!r}; refusing to start"
        )
    return True


def require_data_marker(data_dir: Path) -> None:
    """Raise `DataVolumeRefused` when the marker is required and absent."""
    if not _required():
        return
    marker = data_dir / MARKER_NAME
    try:
        is_marker = stat.S_ISREG(marker.lstat().st_mode)
    except OSError:
        is_marker = False
    if not is_marker:
        raise DataVolumeRefused(
            f"{_SETTING}=1 and {marker} is missing: the encrypted data volume is "
            f"not mounted at {data_dir}. Refusing to start; nothing was written. "
            "Unlock and mount the volume, then start again."
        )


def confine_to_data_dir(path: Path) -> Path:
    """Return `path`, or raise `DataVolumeRefused` if the marker is required and
    `path`, with links resolved, is outside the data directory."""
    if not _required():
        return path
    data_dir = Path(os.environ.get("THERAPY_DATA_DIR", "data")).resolve()
    if not path.resolve().is_relative_to(data_dir):
        raise DataVolumeRefused(
            f"{_SETTING}=1 and {path} is outside the data directory {data_dir}; "
            "refusing to write it off the encrypted volume"
        )
    return path
