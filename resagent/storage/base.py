"""Storage ABC. Local and S3 implementations satisfy this interface."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Iterable


class Storage(ABC):
    @abstractmethod
    def put_bytes(self, key: str, data: bytes) -> str: ...

    @abstractmethod
    def get_bytes(self, key: str) -> bytes: ...

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    @abstractmethod
    def list_prefix(self, prefix: str) -> Iterable[str]: ...

    @abstractmethod
    def delete(self, key: str) -> None: ...

    @abstractmethod
    def uri(self, key: str) -> str: ...

    # JSON helpers built on top of bytes.
    def put_json(self, key: str, obj) -> str:
        return self.put_bytes(key, json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8"))

    def get_json(self, key: str):
        return json.loads(self.get_bytes(key).decode("utf-8"))
