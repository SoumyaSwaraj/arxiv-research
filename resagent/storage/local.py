"""Local filesystem storage backend rooted under config.local_root."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from resagent.storage.base import Storage


class LocalStorage(Storage):
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        p = self.root / key
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def put_bytes(self, key: str, data: bytes) -> str:
        p = self._path(key)
        p.write_bytes(data)
        return self.uri(key)

    def get_bytes(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def exists(self, key: str) -> bool:
        return (self.root / key).exists()

    def list_prefix(self, prefix: str) -> Iterable[str]:
        base = self.root / prefix
        if not base.exists():
            return []
        for p in base.rglob("*"):
            if p.is_file():
                yield str(p.relative_to(self.root))

    def delete(self, key: str) -> None:
        p = self.root / key
        if p.exists():
            p.unlink()

    def uri(self, key: str) -> str:
        return str((self.root / key).resolve())
