"""Geometer Memory Python SDK (`geometer-memory`).

Clean public module entry point for the open-source Geometer Memory Python client.
Re-exports all public symbols from ``geometerdb`` so existing callers using
``import geometerdb`` continue working without modification while new code can
import ``geometer_memory`` directly.
"""

from geometerdb import *  # noqa: F401, F403
import geometerdb as _geometerdb

__version__ = "0.2.0"
__all__ = [name for name in dir(_geometerdb) if not name.startswith("_")]
