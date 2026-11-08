"""Read-only dashboard package.

``sentinel.web.app``     the FastAPI app factory (:func:`create_app`)
``sentinel.web.store``   the SELECT-only query layer
``sentinel.web.__main__`` ``python -m sentinel.web`` binds 127.0.0.1:8010

Import-clean on purpose: this package never imports ``sentinel.engine``,
``sentinel.risk`` or ``sentinel.strategy``, so it cannot reach a code path that
places or modifies an order.
"""

from .app import DEFAULT_HOST, DEFAULT_PORT, READ_ONLY_MESSAGE, build_store, create_app
from .store import ReadOnlyStore, redact_url

__all__ = [
    "create_app",
    "ReadOnlyStore",
    "build_store",
    "redact_url",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "READ_ONLY_MESSAGE",
]
