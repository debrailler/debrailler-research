"""Debrailler clean-room training and data utilities."""

import sys


def assert_no_ultralytics() -> None:
    """Check imports in this process. Checkpoint provenance is verified separately."""
    loaded = [name for name in sys.modules.copy() if name == "ultralytics" or name.startswith("ultralytics.")]
    if loaded:
        raise RuntimeError(f"Forbidden Ultralytics modules imported: {loaded}")
