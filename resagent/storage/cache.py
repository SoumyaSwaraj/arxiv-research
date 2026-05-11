"""Content-hash cache layered on top of any Storage backend."""

from __future__ import annotations

from typing import Any, Callable, Optional

from resagent.storage.base import Storage
from resagent.utils.hashing import stable_key


class Cache:
    def __init__(self, storage: Storage, namespace: str = "cache"):
        self.storage = storage
        self.namespace = namespace.rstrip("/")

    def _key(self, parts: tuple) -> str:
        return f"{self.namespace}/{stable_key(*parts)}.json"

    def get(self, *parts: Any) -> Optional[Any]:
        k = self._key(parts)
        if self.storage.exists(k):
            return self.storage.get_json(k)
        return None

    def put(self, value: Any, *parts: Any) -> str:
        return self.storage.put_json(self._key(parts), value)

    def get_or_compute(self, fn: Callable[[], Any], *parts: Any) -> Any:
        cached = self.get(*parts)
        if cached is not None:
            return cached
        value = fn()
        self.put(value, *parts)
        return value
